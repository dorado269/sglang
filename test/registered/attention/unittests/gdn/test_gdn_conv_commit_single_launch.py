"""The conv rollback after a verify on gfx1250, ReplaySSM and snapshots: one launch writes
the bits of one fused_conv_window_scatter_with_mask per index set."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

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
LAYERS, SLOTS, SCRATCH, DRAFT, WIDTH = 3, 40, 12, 4, 4


def _pools(gen, dim):
    conv = torch.randn(
        LAYERS, SLOTS + 1, dim, WIDTH - 1, device=DEVICE, generator=gen
    ).to(torch.bfloat16)
    # one [dim, DRAFT + WIDTH - 2] row per scratch row; step t's window is columns t..t+2
    storage = torch.randn(
        LAYERS, SCRATCH + 1, dim, DRAFT + WIDTH - 2, device=DEVICE, generator=gen
    ).to(torch.bfloat16)
    layer, row, channel, col = storage.stride()
    window = storage.as_strided(
        (LAYERS, SCRATCH + 1, DRAFT, dim, WIDTH - 1), (layer, row, col, channel, col)
    )
    return conv, window


def _indices(gen, n, dtype, track):
    slots = torch.randperm(SLOTS, device=DEVICE, generator=gen)[: 2 * n] + 1
    rows = slots[:n].clone()
    steps = torch.randint(-1, DRAFT, (n,), device=DEVICE, generator=gen)
    steps[-1] = DRAFT - 1
    if n > 2:
        rows[0] = -1  # a graph-padding row
    track_steps = torch.where(
        torch.rand(n, device=DEVICE, generator=gen) < 0.5, -1, steps.clamp(min=0)
    )
    return dict(
        state_batch_indices=rows.to(dtype),
        last_correct_step_indices=steps.to(dtype),
        mamba_track_indices=slots[n:].to(dtype) if track else None,
        mamba_steps_to_track=track_steps.to(dtype) if track else None,
    )


def _commit(conv, window, gfx1250, **indices):
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as mod
    from sglang.kernels.ops.mamba import mamba_state_scatter_triton as scatter

    ring = torch.empty(1, 1, 16, 1, device=DEVICE)
    state = SimpleNamespace(
        conv=[conv.clone()],
        intermediate_conv_window=[window],
        temporal=ring,
        replayssm_d=ring,
        replayssm_k=ring,
        replayssm_g=ring,
        replayssm_rawv=ring,
        replayssm_rawk=ring,
    )
    with (
        mock.patch.object(mod, "commit_gdn_replayssm_spec"),
        mock.patch.object(mod, "commit_gdn_replayssm_circular"),
        mock.patch.object(mod, "is_gfx1250_supported", return_value=gfx1250),
        mock.patch.object(
            scatter,
            "fused_conv_window_scatter_with_mask",
            wraps=scatter.fused_conv_window_scatter_with_mask,
        ) as per_set,
    ):
        mod.commit_gdn_replayssm_after_verify(
            spec_state=state,
            write_pos=None,
            cache_base=None,
            is_flush=None,
            replay_indices=indices["state_batch_indices"],
            accept_lens=indices["last_correct_step_indices"] + 1,
            fold_every_commit=True,
            null_block_id=-1,
            **indices,
        )
    torch.cuda.synchronize()
    sets = 1 if indices["mamba_track_indices"] is None else 2
    assert per_set.call_count == (0 if gfx1250 else sets)
    return state.conv[0]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("src_rows", [False, True])
@pytest.mark.parametrize("n", [1, 4, 11])
@pytest.mark.parametrize("dim", [1000, 10240])
def test_single_launch_matches_per_set(dtype, track, src_rows, n, dim):
    gen = torch.Generator(device=DEVICE).manual_seed(n * 131 + dim + int(track))
    conv, window = _pools(gen, dim)
    indices = _indices(gen, n, dtype, track)
    if src_rows:
        indices["src_indices_raw"] = (
            torch.randperm(SCRATCH, device=DEVICE, generator=gen)[:n] + 1
        ).to(dtype)
    reference = _commit(conv, window, False, **indices)
    single = _commit(conv, window, True, **indices)
    assert torch.equal(single.view(torch.int16), reference.view(torch.int16))
    assert not torch.equal(reference, conv)


@pytest.mark.parametrize("track", [False, True])
def test_snapshot_commit_takes_the_same_launch(track):
    from sglang.kernels.ops.mamba import mamba_state_scatter_triton as scatter

    gen = torch.Generator(device=DEVICE).manual_seed(5)
    conv, window = _pools(gen, 10240)
    indices = list(_indices(gen, 11, torch.int64, track).values())
    results = []
    for gfx1250 in (False, True):
        caches = SimpleNamespace(conv=[conv.clone()], intermediate_conv_window=[window])
        with (
            mock.patch.object(scatter, "is_gfx1250_supported", return_value=gfx1250),
            mock.patch.object(
                scatter,
                "fused_conv_window_scatter_multi",
                wraps=scatter.fused_conv_window_scatter_multi,
            ) as multi,
        ):
            scatter.scatter_conv_windows_after_mtp_verify(caches, *indices)
        assert multi.call_count == int(not gfx1250)
        results.append(caches.conv[0])
    assert torch.equal(*(x.view(torch.int16) for x in results))
    assert not torch.equal(results[0], conv)


def test_returns_false_without_launching_on_unfit_inputs():
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_sets_scatter,
    )

    gen = torch.Generator(device=DEVICE).manual_seed(3)
    conv, window = _pools(gen, 96)
    before = conv.clone()
    rows, steps, track, track_steps = _indices(gen, 4, torch.int32, True).values()
    for dst, src, *indices in (
        (conv, window, rows[None], steps[None]),  # 2-D indices
        (conv, window, rows.float(), steps),
        (conv, window, rows[:3], steps),
        (conv, window, rows, steps, track, None),  # half a track set
        (conv, window, rows[:2], steps[:2], track, track_steps, rows[:2]),
        (conv, window, rows, steps, None, None, rows[:2]),
        (conv.transpose(2, 3), window.transpose(3, 4), rows, steps),
        (conv, window.float(), rows, steps),
    ):
        assert not fused_conv_window_sets_scatter(dst, src, *indices)
    torch.cuda.synchronize()
    assert torch.equal(conv, before)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
