"""Fused FP8 KV write of MHATokenToKVPool.set_kv_buffer (taken on gfx1250 for a plain
float8_e4m3fn NHD cache): the cache bytes must equal the unfused path (K / V cast with .to(fp8) + store_cache),
including store_cache's skip of the reserved CUDA-graph padding slot 0, for every bf16 and
fp16 value (NaN for values beyond the FP8 range, inf and NaN)."""

import pytest
import torch

from sglang.srt.mem_cache import memory_pool as mp
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, suite="stage-b-test-1-gpu-small")
register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HEADS, DIM = 2, 256
ROW = HEADS * DIM
SLOTS = 4096
FP8 = torch.float8_e4m3fn


def _kv(n: int, seed: int, scale: float = 3.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # K as a column slice of a wider qkv row (strided), V contiguous.
    qkv = (
        torch.randn(n, 8 * DIM + 2 * ROW, device="cuda", generator=g) * scale
    ).bfloat16()
    k = qkv[:, 8 * DIM : 8 * DIM + ROW].view(n, HEADS, DIM)
    v = qkv[:, 8 * DIM + ROW :].reshape(n, HEADS, DIM).contiguous()
    return k, v


def _reference(k, v, loc):
    from sglang.kernels.ops.kvcache.kvcache import store_cache

    kc = torch.zeros(SLOTS, HEADS, DIM, dtype=torch.uint8, device="cuda")
    vc = torch.zeros_like(kc)
    store_cache(
        k.to(FP8).view(torch.uint8).reshape(-1, ROW),
        v.to(FP8).view(torch.uint8).reshape(-1, ROW),
        kc.view(-1, ROW),
        vc.view(-1, ROW),
        loc,
        row_bytes=ROW,
        v_row_bytes=ROW,
        size_limit=SLOTS,
    )
    return kc, vc


def _fused(k, v, loc):
    kc = torch.zeros(SLOTS, HEADS, DIM, dtype=torch.uint8, device="cuda")
    vc = torch.zeros_like(kc)
    mp._fp8_store_kv(k, v, kc.view(FP8), vc.view(FP8), loc)
    return kc, vc


@pytest.mark.parametrize("n", [1, 4, 16, 40, 128, 256])
def test_bytes_equal_unfused(n: int) -> None:
    k, v = _kv(n, n)
    g = torch.Generator(device="cuda").manual_seed(100 + n)
    loc = torch.randperm(SLOTS - 1, device="cuda", generator=g)[:n].to(torch.int64) + 1
    kr, vr = _reference(k, v, loc)
    kf, vf = _fused(k, v, loc)
    assert torch.equal(kr, kf) and torch.equal(vr, vf)


def test_padding_slot_zero_is_skipped() -> None:
    n = 8
    k, v = _kv(n, 7)
    loc = torch.tensor([5, 0, 9, 0, 11, 12, 0, 13], device="cuda", dtype=torch.int64)
    kr, vr = _reference(k, v, loc)
    kf, vf = _fused(k, v, loc)
    assert torch.equal(kr, kf) and torch.equal(vr, vf)
    assert not kf[0].any() and not vf[0].any()


def test_applies_only_to_plain_fp8_rows() -> None:
    class _Pool:
        use_hnd = False
        kv_cache_layout = "nhd"
        dtype = FP8
        row_dim = ROW
        v_row_dim = ROW
        _store_kv_layer = mp.MHATokenToKVPool._store_kv_layer

    k, v = _kv(4, 1)
    loc = torch.arange(1, 5, device="cuda")
    assert mp._fp8_store_kv_applies(_Pool(), k, v, loc) == mp._is_gfx1250
    pool = _Pool()
    pool.dtype = torch.bfloat16
    assert not mp._fp8_store_kv_applies(pool, k, v, loc)
    pool = _Pool()
    pool.use_hnd = True
    assert not mp._fp8_store_kv_applies(pool, k, v, loc)
    pool = _Pool()
    pool.dtype = torch.float8_e4m3fnuz
    assert not mp._fp8_store_kv_applies(pool, k, v, loc)
    # The kernel reads loc[t] at loc + t: a strided loc keeps the unfused path.
    assert not mp._fp8_store_kv_applies(
        _Pool(), k, v, torch.arange(1, 9, device="cuda")[::2]
    )


def test_loc_outside_the_cache_writes_nothing() -> None:
    # The cache is a view into a larger buffer: rows before and after it must stay zero.
    pad = 8
    k, v = _kv(6, 3)
    loc = torch.tensor([3, -1, SLOTS, 7, SLOTS + 5, -pad], device="cuda")
    kb = torch.zeros(SLOTS + 2 * pad, HEADS, DIM, dtype=torch.uint8, device="cuda")
    vb = torch.zeros_like(kb)
    mp._fp8_store_kv(k, v, kb[pad:-pad].view(FP8), vb[pad:-pad].view(FP8), loc)
    kr, vr = _reference(k[[0, 3]], v[[0, 3]], loc[[0, 3]])
    assert torch.equal(kb[pad:-pad], kr) and torch.equal(vb[pad:-pad], vr)
    for b in (kb, vb):
        assert not b[:pad].any() and not b[-pad:].any()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_every_value_equals_unfused(dtype: torch.dtype) -> None:
    # All 65536 bit patterns: in range, rounding ties, subnormals, beyond the FP8 range
    # (NaN with the sign in torch's cast), inf and NaN.
    bits = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda")
    k = bits.to(torch.int16).view(dtype).view(-1, HEADS, DIM)
    v = k.flip(0).contiguous()
    loc = torch.arange(1, k.shape[0] + 1, device="cuda")
    kr, vr = _reference(k, v, loc)
    kf, vf = _fused(k, v, loc)
    assert torch.equal(kr, kf) and torch.equal(vr, vf)
