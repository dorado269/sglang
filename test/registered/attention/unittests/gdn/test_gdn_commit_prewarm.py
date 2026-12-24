"""Engine init builds every kernel of the ReplaySSM commit on gfx1250: no graph capture at
init reaches that commit, so a specialization it misses is compiled under a request."""

from types import SimpleNamespace

import pytest
import torch
import triton

from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and is_gfx1250_supported()),
        reason="the commit is built at init on gfx1250 only",
    ),
]

LAYERS, SLOTS, H, HV, D, RING, WINDOW = 2, 100, 2, 6, 128, 16, 4
DEVICE, DTYPE = "cuda", torch.bfloat16
CONV_DIM = (2 * H + HV) * D


def _pool():
    def rand(*shape, dtype=DTYPE):
        return torch.randn(LAYERS, *shape, device=DEVICE).to(dtype) * 0.1

    storage = rand(SLOTS, CONV_DIM, WINDOW + 2)
    layer, slot, channel, _ = storage.stride()
    state = SimpleNamespace(
        temporal=rand(SLOTS, HV, D, D),
        replayssm_d=rand(SLOTS, HV, RING, D),
        replayssm_k=rand(SLOTS, H, RING, D),
        replayssm_g=-rand(SLOTS, HV, RING, dtype=torch.float32).abs(),
        replayssm_rawv=rand(SLOTS, HV, RING, D),
        replayssm_rawk=rand(SLOTS, H, RING, D),
        conv=[rand(SLOTS, CONV_DIM, 3)],
        intermediate_conv_window=[
            storage.as_strided(
                (LAYERS, SLOTS, WINDOW, CONV_DIM, 3), (layer, slot, 1, channel, 1)
            )
        ],
    )
    cursors = dict(
        write_pos=torch.zeros(SLOTS, dtype=torch.int32, device=DEVICE),
        cache_base=torch.zeros(SLOTS, dtype=torch.int32, device=DEVICE),
        is_flush=torch.zeros(SLOTS, dtype=torch.int8, device=DEVICE),
    )
    return state, cursors


@pytest.mark.parametrize("has_track", [False, True])
def test_no_commit_compiles_after_the_prewarm(has_track):
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    state, cursors = _pool()
    tensors = (state.temporal, state.conv[0], *cursors.values())
    before = [x.clone() for x in tensors]
    mode = dict(fold_every_commit=True, max_spec_len=WINDOW)
    max_rows = 48
    gdn.prewarm_gdn_replayssm_commit(
        spec_state=state, **cursors, max_rows=max_rows, has_track=has_track, **mode
    )
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(tensors, before))

    compiled, previous = [], triton.knobs.compilation.listener
    triton.knobs.compilation.listener = lambda **event: compiled.append(event)
    try:
        for rows in range(1, max_rows + 1):
            slots = torch.randperm(max_rows, device=DEVICE)[:rows].int()
            accepted = torch.randint(1, WINDOW + 1, (rows,), device=DEVICE).int()
            track = torch.arange(rows, device=DEVICE) + max_rows
            gdn.commit_gdn_replayssm_after_verify(
                spec_state=state,
                **cursors,
                state_batch_indices=slots,
                replay_indices=slots,
                accept_lens=accepted,
                last_correct_step_indices=(accepted - 1).long(),
                mamba_track_indices=track if has_track else None,
                mamba_steps_to_track=track % 2 - 1 if has_track else None,
                **mode,
            )
        torch.cuda.synchronize()
    finally:
        triton.knobs.compilation.listener = previous
    names = [event["src"].name for event in compiled]
    assert not names
    assert not torch.equal(state.temporal, before[0])
