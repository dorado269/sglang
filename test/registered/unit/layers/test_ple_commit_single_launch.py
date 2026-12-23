"""The single-launch PLE side-state commit (used on gfx1250) writes the bits of one
fused_mamba_state_scatter_with_mask per (state, index set)."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    fused_state_pairs_scatter_with_mask,
)
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and is_gfx1250_supported()),
        reason="the single launch is used on gfx1250 only",
    ),
]

DEVICE = "cuda"
SLOTS, SCRATCH, DRAFT = 40, 12, 4


def _pools(gen, layers=3, dim=96, width=3, context=9, slot_pad=0):
    conv = torch.randn(
        layers, SLOTS + 1 + slot_pad, dim, width, device=DEVICE, generator=gen
    )
    conv = conv.to(torch.bfloat16)[:, : SLOTS + 1]
    inter_conv = torch.randn(
        layers, SCRATCH + 1, DRAFT, dim, width, device=DEVICE, generator=gen
    ).to(torch.bfloat16)
    ctx = torch.randint(0, 1 << 40, (SLOTS + 1, context), device=DEVICE, generator=gen)
    inter_ctx = torch.randint(
        0, 1 << 40, (SCRATCH + 1, DRAFT, context), device=DEVICE, generator=gen
    )
    return conv, inter_conv, ctx, inter_ctx


def _indices(gen, n, dtype, track, src_rows):
    slots = torch.randperm(SLOTS, device=DEVICE, generator=gen)[: 2 * n] + 1
    rows = slots[:n].clone()
    steps = torch.randint(-1, DRAFT, (n,), device=DEVICE, generator=gen)
    steps[-1] = DRAFT - 1
    if n > 2:
        rows[0] = -1
    out = dict(
        state_indices_tensor=rows.to(dtype),
        last_correct_step_indices=steps.to(dtype),
        mamba_track_indices=None,
        mamba_steps_to_track=None,
        src_indices_raw=None,
    )
    if track:
        out["mamba_track_indices"] = slots[n:].to(dtype)
        out["mamba_steps_to_track"] = torch.where(
            torch.rand(n, device=DEVICE, generator=gen) < 0.5, -1, steps.clamp(min=0)
        ).to(dtype)
    if src_rows:
        out["src_indices_raw"] = (
            torch.randperm(SCRATCH, device=DEVICE, generator=gen)[:n] + 1
        ).to(dtype)
    return out


def _router(conv, inter_conv, ctx, inter_ctx):
    from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

    parts = {}
    if conv is not None:
        parts[SHORT_CONV_PART] = SimpleNamespace(
            conv_state=conv, intermediate_conv_state=inter_conv
        )
    if ctx is not None:
        parts[NGRAM_PART] = SimpleNamespace(context=ctx, intermediate_context=inter_ctx)
    return SimpleNamespace(part_view=parts.get)


def _commit(single, pools, idx):
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as mod

    pools = [None if t is None else t.clone() for t in pools]
    launched = []

    def single_launch(*args):
        launched.append(single and fused_state_pairs_scatter_with_mask(*args))
        return launched[-1]

    with mock.patch.object(mod, "fused_state_pairs_scatter_with_mask", single_launch):
        mod.commit_ple_states_after_verify(_router(*pools), **idx)
    torch.cuda.synchronize()
    assert launched == [single]
    return [t for t in pools if t is not None]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("src_rows", [False, True])
@pytest.mark.parametrize("parts", ["both", "conv", "ngram"])
@pytest.mark.parametrize("n", [1, 4, 11])
def test_single_launch_matches_per_pair(dtype, track, src_rows, parts, n):
    gen = torch.Generator(device=DEVICE).manual_seed(
        n * 7 + int(track) + 2 * int(src_rows)
    )
    conv, inter_conv, ctx, inter_ctx = _pools(gen, slot_pad=3 if n == 4 else 0)
    if parts == "conv":
        ctx = inter_ctx = None
    if parts == "ngram":
        conv = inter_conv = None
    pools = (conv, inter_conv, ctx, inter_ctx)
    idx = _indices(gen, n, dtype, track, src_rows)
    ref = _commit(False, pools, idx)
    out = _commit(True, pools, idx)
    before = [t for t in pools if t is not None]
    assert any(not torch.equal(a, b) for a, b in zip(ref, before))
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


def test_falls_back_on_unfit_inputs():
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    conv, inter_conv, ctx, inter_ctx = _pools(gen)
    idx = _indices(gen, 4, torch.int32, True, True)
    rows, steps = idx["state_indices_tensor"], idx["last_correct_step_indices"]
    pairs = [(conv, inter_conv), (ctx.unsqueeze(0), inter_ctx.unsqueeze(0))]
    # three pairs, strided entries, 2-D indices, track rows without commit rows
    # but with source rows: nothing launched
    assert not fused_state_pairs_scatter_with_mask(pairs * 2, rows, steps)
    assert not fused_state_pairs_scatter_with_mask(
        pairs,
        rows[:0],
        steps[:0],
        idx["mamba_track_indices"],
        idx["mamba_steps_to_track"],
        idx["src_indices_raw"][:0],
    )
    assert not fused_state_pairs_scatter_with_mask(
        [(conv.transpose(2, 3), inter_conv.transpose(3, 4))], rows, steps
    )
    assert not fused_state_pairs_scatter_with_mask(pairs, rows[:, None], steps)
    assert not fused_state_pairs_scatter_with_mask(pairs, rows, steps.float())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
