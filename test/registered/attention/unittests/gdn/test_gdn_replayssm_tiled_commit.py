"""Tiled GDN ReplaySSM commit: bit for bit the stock compact commit, on SM 10.x and gfx1250
where it is enabled. The gfx1250 row commit: within bf16 rounding of the stock commit."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")


def _tiled_arch() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.version.hip is not None:
        return is_gfx1250_supported()
    return torch.cuda.get_device_capability()[0] == 10


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _tiled_arch(),
        reason="the tiled commit is enabled on SM 10.x and gfx1250 only",
    ),
]


@pytest.fixture
def no_row_commit():
    """gfx1250 takes the row commit ahead of the tiled and stock commits; tests that
    compare those two pin it off."""
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    with mock.patch.object(gdn, "_row_commit_enabled", return_value=False):
        yield


def _gfx1250() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and is_gfx1250_supported()
    )


DEVICE = "cuda"
LAYERS, SLOTS, D, RING = 2, 12, 128, 16
B = 4  # request rows of each case
# (H, HV): HV / H = 4, and Qwen3.8 at TP1 (16 key / 48 value heads, HV / H = 3)
HEADS = [(2, 8), (16, 48)]


def _no_occupancy_floor(gdn):
    """The small cases here are below the occupancy bounds: lift them."""
    return mock.patch.multiple(
        gdn,
        _TILED_COMMIT_MIN_PROGRAMS_PER_SM=0,
        _TILED_COMMIT_MIN_PROGRAMS_PER_SM_TRACK=0,
        _TILED_COMMIT_GFX1250_MIN_PROGRAMS_PER_CU=0,
    )


def _cursor(values, *, strided: bool):
    """A copy (the commit advances cursors in place), own array or stride-2 column."""
    if not strided:
        return values.clone()
    out = torch.empty_strided(
        values.shape, (2,), dtype=values.dtype, device=values.device
    )
    out.copy_(values)
    return out


def _case(
    seed: int,
    *,
    residual: bool,
    track: bool,
    strided: bool = False,
    heads=HEADS[0],
    dtype=torch.bfloat16,
    rows_kind: str = "fold",
    dim: int = D,
):
    """rows_kind "fold": every row folds below a full ring; "mixed": row 1 folds a full
    ring (its track snapshot spans the whole ring) and row 3 does not fold, so with track
    rows it only snapshots one step."""
    H, HV = heads
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def rand(*shape, scale):
        return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).to(dtype)

    state = rand(LAYERS, SLOTS, HV, dim, dim, scale=0.05)
    caches = dict(
        d_cache=rand(LAYERS, SLOTS, HV, RING, dim, scale=0.05),
        k_cache=rand(LAYERS, SLOTS, H, RING, dim, scale=0.09),
        g_cache=-torch.rand(LAYERS, SLOTS, HV, RING, device=DEVICE, generator=gen)
        * 0.5,
        d_residual_cache=rand(LAYERS, SLOTS, HV, RING, dim, scale=1e-4)
        if residual
        else None,
        k_residual_cache=rand(LAYERS, SLOTS, H, RING, dim, scale=1e-4)
        if residual
        else None,
    )
    rows = dict(
        state_batch_indices=torch.tensor(
            [3, 7, -1, 1], dtype=torch.int32, device=DEVICE
        ),
        replay_indices=torch.tensor([0, 5, 9, 2], dtype=torch.int64, device=DEVICE),
        accept_lens=torch.tensor([3, 7, 2, 1], dtype=torch.int32, device=DEVICE),
    )
    if track:
        rows.update(
            mamba_track_indices=torch.tensor(
                [10, 11, -1, 4], dtype=torch.int64, device=DEVICE
            ),
            mamba_steps_to_track=torch.tensor(
                [1, 6, -1, 0], dtype=torch.int32, device=DEVICE
            ),
        )
    write_pos = torch.zeros(SLOTS, dtype=torch.int32, device=DEVICE)
    history = [3, 12, 2, 1] if rows_kind == "fold" else [3, RING, 2, 1]
    write_pos[rows["replay_indices"]] = torch.tensor(history, device=DEVICE).int()
    is_flush = torch.ones(SLOTS, dtype=torch.int8, device=DEVICE)
    if rows_kind == "mixed":
        is_flush[2] = 0  # row 3
    cursors = dict(
        write_pos=write_pos,
        cache_base=torch.randint(0, RING, (SLOTS,), device=DEVICE, generator=gen).int(),
        is_flush=is_flush,
    )
    cursors = {k: _cursor(v, strided=strided) for k, v in cursors.items()}
    return state, caches, rows, cursors


def _commit(gdn, state, caches, rows, cursors):
    out = state.clone()
    cur = {k: _cursor(v, strided=v.stride(0) != 1) for k, v in cursors.items()}
    gdn.commit_gdn_replayssm_circular(
        checkpoint_state=out, **caches, **rows, **cur, null_block_id=-1
    )
    torch.cuda.synchronize()
    return out, cur


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("track", [True, False])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows_kind", ["fold", "mixed"])
@pytest.mark.usefixtures("no_row_commit")
def test_tiled_equals_stock(seed, residual, track, strided, heads, dtype, rows_kind):
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    H, HV = heads
    state, caches, rows, cursors = _case(
        seed,
        residual=residual,
        track=track,
        strided=strided,
        heads=heads,
        dtype=dtype,
        rows_kind=rows_kind,
    )
    with mock.patch.object(gdn, "_use_tiled_commit", return_value=False):
        stock, stock_cur = _commit(gdn, state, caches, rows, cursors)
    with _no_occupancy_floor(gdn):
        assert gdn._use_tiled_commit(
            state, caches["d_cache"], caches["k_cache"], H, HV, D, D, B, track
        )
        tiled, tiled_cur = _commit(gdn, state, caches, rows, cursors)
    assert torch.equal(tiled.view(torch.int16), stock.view(torch.int16))
    for name in stock_cur:
        assert torch.equal(tiled_cur[name], stock_cur[name]), name
    assert not torch.equal(stock, state)  # the commit did fold


@pytest.mark.skipif(torch.version.hip is None, reason="gfx1250 splits K into tiles")
@pytest.mark.parametrize("dim", [64, 256])
@pytest.mark.parametrize("track", [True, False])
@pytest.mark.parametrize("rows_kind", ["fold", "mixed"])
@pytest.mark.usefixtures("no_row_commit")
def test_k_split_of_other_widths_equals_stock(dim, track, rows_kind):
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    H, HV = HEADS[0]
    state, caches, rows, cursors = _case(
        2, residual=True, track=track, rows_kind=rows_kind, dim=dim
    )
    with mock.patch.object(gdn, "_use_tiled_commit", return_value=False):
        stock, stock_cur = _commit(gdn, state, caches, rows, cursors)
    with _no_occupancy_floor(gdn):
        assert gdn._use_tiled_commit(
            state, caches["d_cache"], caches["k_cache"], H, HV, dim, dim, B, track
        )
        tiled, tiled_cur = _commit(gdn, state, caches, rows, cursors)
    assert torch.equal(tiled.view(torch.int16), stock.view(torch.int16))
    for name in stock_cur:
        assert torch.equal(tiled_cur[name], stock_cur[name]), name


@pytest.mark.skipif(torch.version.hip is None, reason="gfx1250's occupancy floor")
@pytest.mark.parametrize("track", [True, False])
def test_default_floor_keeps_one_request_on_the_stock_commit(track):
    """Qwen3.8 at TP1 (36 layers, 16 key / 48 value heads) on the GPU's own CU count. The
    tiled commit's floor only: on gfx1250 a bf16 state with the 16-record ring takes the
    row commit ahead of both, one request included."""
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the floor is per CU; the batches below are for 256")
    H, HV = HEADS[1]
    state = SimpleNamespace(dtype=torch.bfloat16, shape=(36, SLOTS, HV, D, D))
    ring = torch.empty(1, RING, D, dtype=torch.bfloat16, device=DEVICE)
    tiled = [
        gdn._use_tiled_commit(state, ring, ring, H, HV, D, D, batch, track)
        for batch in (1, 2, 24)
    ]
    assert tiled == [False, True, True]


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("track", [True, False])
def test_fp32_state_takes_the_stock_commit(seed, track):
    """Not pinned: on gfx1250 the served dispatch, row commit available, keeps an fp32
    state on the stock commit."""
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    H, HV = HEADS[0]
    state, caches, rows, cursors = _case(seed, residual=True, track=track)
    state = state.float()
    with mock.patch.object(gdn, "_use_tiled_commit", return_value=False):
        stock, stock_cur = _commit(gdn, state, caches, rows, cursors)
    with _no_occupancy_floor(gdn):
        assert not gdn._use_row_commit(state, caches["d_cache"], D)
        assert not gdn._use_tiled_commit(
            state, caches["d_cache"], caches["k_cache"], H, HV, D, D, B, track
        )
        assert gdn._use_tiled_commit(
            state.to(torch.bfloat16),
            caches["d_cache"],
            caches["k_cache"],
            H,
            HV,
            D,
            D,
            B,
            track,
        )  # only the state dtype stops it
        served, served_cur = _commit(gdn, state, caches, rows, cursors)
    assert torch.equal(served.view(torch.int32), stock.view(torch.int32))
    for name in stock_cur:
        assert torch.equal(served_cur[name], stock_cur[name]), name


def _live_rows(rows, n_history: int, *, alias: bool):
    """Accepted lengths and track steps that a ring of ``n_history`` records allows
    (no track snapshot without a record); ``alias``: row 0 snapshots into its own slot."""
    accept = rows["accept_lens"].clamp(max=n_history)
    rows = dict(rows, accept_lens=accept)
    if "mamba_track_indices" in rows:
        steps = torch.minimum(rows["mamba_steps_to_track"], accept - 1)
        track = rows["mamba_track_indices"].clone()
        if alias:
            track[0] = rows["state_batch_indices"][0]
        rows.update(mamba_track_indices=track, mamba_steps_to_track=steps)
    return rows


def _poison_dead_records(caches, cursors, rows, n_history: int):
    """NaN in every ring record outside the rows' live ``n_history``: a read of one shows."""
    base = cursors["cache_base"].tolist()
    live = {
        (slot, (base[slot] + t) % RING)
        for slot in rows["replay_indices"].tolist()
        for t in range(n_history)
    }
    for slot in range(SLOTS):
        for pos in range(RING):
            if (slot, pos) in live:
                continue
            for name in ("d_cache", "k_cache", "d_residual_cache", "k_residual_cache"):
                if caches[name] is not None:
                    caches[name][:, slot, :, pos] = float("nan")
            caches["g_cache"][:, slot, :, pos] = float("nan")


@pytest.mark.skipif(not _gfx1250(), reason="the row commit is enabled on gfx1250 only")
def test_row_commit_takes_bf16_states_with_the_16_record_ring_only():
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    state, caches, _, _ = _case(0, residual=False, track=False)
    ring = caches["d_cache"]
    assert gdn._use_row_commit(state, ring, D)
    assert not gdn._use_row_commit(state.float(), ring, D)  # fp32: the stock commit
    assert not gdn._use_row_commit(state.half(), ring, D)
    assert not gdn._use_row_commit(state, ring[..., : RING // 2, :], D)


@pytest.mark.skipif(not _gfx1250(), reason="the row commit is enabled on gfx1250 only")
@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("n_history", [0, 1, 2, 3, RING])
@pytest.mark.parametrize("track", ["none", "track", "alias"])
@pytest.mark.parametrize("poison", [False, True])
def test_row_commit_matches_stock(heads, n_history, track, poison):
    """Not bit for bit the stock commit (it folds in fp32 in another order): within bf16
    rounding of it, reading only the live records, with the same cursors."""
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    state, caches, rows, cursors = _case(
        3, residual=True, track=track != "none", heads=heads
    )
    rows = _live_rows(rows, n_history, alias=track == "alias")
    cursors["write_pos"][rows["replay_indices"]] = n_history
    if poison:
        _poison_dead_records(caches, cursors, rows, n_history)
    assert gdn._use_row_commit(state, caches["d_cache"], D)
    with (
        mock.patch.object(gdn, "_row_commit_enabled", return_value=False),
        mock.patch.object(gdn, "_use_tiled_commit", return_value=False),
    ):
        stock, stock_cur = _commit(gdn, state, caches, rows, cursors)
    row, row_cur = _commit(gdn, state, caches, rows, cursors)
    assert torch.isfinite(stock.float()).all()
    assert torch.isfinite(row.float()).all()
    torch.testing.assert_close(row.float(), stock.float(), rtol=2**-6, atol=1e-5)
    for name in stock_cur:
        assert torch.equal(row_cur[name], stock_cur[name]), name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
