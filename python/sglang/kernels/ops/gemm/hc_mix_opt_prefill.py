"""``hc_mix_opt`` for prefill-sized row counts: HC norm + low-rank mix (+ the previous
combine) in three launches that pass the residual streams through memory once.

* down (Gluon): grid (row block, K split). A program walks the K chunks of its split,
  Tensor Data Mover copies one chunk ahead: it forms the pending combine
  ``h + 2 sigmoid(g / HC) * y``, writes it back, and multiplies ``x * (1 + w)`` by the down
  and inject weights. The sum of squares of the raw residual comes out of the same pass, so
  the RMSNorm needs none of its own.
* reduce (Triton): scales each branch's partial products by its ``rsqrt(mean(x^2) + eps)``
  and sums them into ``t = SiLU(down / HC)`` (BF16) and the inject logits (FP32).
* up (Gluon): grid (row block, column block): the up projection, one accumulator per branch,
  with the sigmoid gate, the norm and the branch mean in its epilogue.

The rounding points are those of ``hc_mix_opt``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm.hc_mix_opt import gfx1250_gluon_available

_NUM_BUFFERS = 2
_BLOCK_R = 64


@triton.jit(do_not_specialize=["num_rows"])
def _hc_prefill_reduce_kernel(
    part_ptr,
    ss_ptr,
    t_ptr,
    g_ptr,
    rstd_ptr,
    num_rows,
    inv_hc,
    eps,
    HC: tl.constexpr,
    HS: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    NP: tl.constexpr,
    SPB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """grid (row block, R / BLOCK_R + 1): t chunks; the last column of programs writes the
    per-branch rstd and the inject logits."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rb = tl.program_id(1)
    mask_m = rows < num_rows
    rows = rows.to(tl.int64)
    offs_c = tl.arange(0, HC)
    offs_s = tl.arange(0, SPB)
    r = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    split = (rows[:, None, None] * HC + offs_c[None, :, None]) * SPB + offs_s
    part = tl.load(
        part_ptr + split[:, :, :, None] * NP + r[None, None, None, :],
        mask=mask_m[:, None, None, None] & (r < NP)[None, None, None, :],
        other=0.0,
    )
    ss = tl.load(ss_ptr + split, mask=mask_m[:, None, None], other=0.0)
    rstd = tl.rsqrt(tl.sum(ss, axis=2) / HS + eps)
    a = tl.sum(tl.sum(part, axis=2) * rstd[:, :, None], axis=1)
    if rb * BLOCK_R < R:
        a = a * inv_hc
        d = 1.0 + tl.exp2(a * -1.4426950408889634)
        tl.store(
            t_ptr + rows[:, None] * R + r[None, :],
            (a * tl.rsqrt(d * d)).to(t_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
    else:
        tl.store(
            rstd_ptr + rows[:, None] * HC + offs_c[None, :],
            rstd,
            mask=mask_m[:, None],
        )
        if NI > 0:
            tl.store(
                g_ptr + rows[:, None] * NI + (r - R)[None, :],
                a,
                mask=mask_m[:, None] & (r < NP)[None, :],
            )


def _split_rank(r: int) -> tuple[int, int]:
    """r = n1 + n2, n1 the largest power of two in it."""
    n1 = 1 << (r.bit_length() - 1)
    return n1, r - n1


def _block_k(r: int) -> int:
    """K columns of a chunk: the down kernel's buffers fit the LDS for 128 up to rank 320."""
    return 128 if r <= 320 else 64


def _down_tile(rows: int, hc: int, hs: int, block_k: int, wgps: int) -> tuple[int, int]:
    """(row block, K splits per branch): the first tile that gives no WGP a second
    program. Deep row blocks reload the weights less often, so many rows take the last."""
    for block_m, spb in ((32, 4), (64, 4), (64, 2), (128, 2)):
        splits_fit = hs % (spb * block_k) == 0 and hs // (spb * block_k) >= _NUM_BUFFERS
        if splits_fit and triton.cdiv(rows, block_m) * hc * spb <= wgps:
            return block_m, spb
    return 128, 1


def _up_tile(rows: int) -> tuple[int, int, int]:
    """(row block, column block, warps), tuned on MI455 at HS=2560."""
    if rows <= 768:
        return 64, 32, 4
    return (256, 64, 16) if rows > 4096 else (128, 128, 16)


def _tdm_readable(t: torch.Tensor) -> bool:
    """TDM copies of 2-byte elements need 16-byte bases and rows."""
    return t.stride(-1) == 1 and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0


def hc_mix_opt_prefill_supported(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    norm_weight: torch.Tensor,
    hc: int,
    hs: int,
    inject_weight: torch.Tensor | None = None,
    pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    k = hc * hs
    r = w_down.shape[0]
    _, n2 = _split_rank(r)
    weights = [w_down, w_up, norm_weight]
    if inject_weight is not None:
        weights.append(inject_weight)
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] >= 1
        and x.shape[1] == k
        and _tdm_readable(x)
        and all(w.dtype == x.dtype and w.is_contiguous() for w in weights)
        and w_down.shape == (r, k)
        and w_up.shape == (k, r)
        and norm_weight.shape == (k,)
        and w_down.data_ptr() % 16 == 0
        and w_up.data_ptr() % 16 == 0
        and (inject_weight is None or inject_weight.shape == (hc, k))
        and hc in (2, 4)
        and hs % 128 == 0
        and hs // _block_k(r) >= _NUM_BUFFERS
        and r % _BLOCK_R == 0
        and r <= 512
        and n2 & (n2 - 1) == 0
        and (
            pending is None or (_tdm_readable(pending[0]) and _tdm_readable(pending[1]))
        )
        and gfx1250_gluon_available()
    )


def hc_mix_opt_prefill(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    norm_weight: torch.Tensor,
    hc: int,
    hs: int,
    eps: float,
    inject_weight: torch.Tensor | None = None,
    pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Same contract as ``hc_mix_opt``."""
    m, k = x.shape
    r = w_down.shape[0]
    n1, n2 = _split_rank(r)
    ni = 0 if inject_weight is None else hc
    np_ = r + ni
    wgps = torch.cuda.get_device_properties(x.device).multi_processor_count
    block_k = _block_k(r)
    down_m, spb = _down_tile(m, hc, hs, block_k, wgps)
    new = lambda shape, dtype: torch.empty(shape, dtype=dtype, device=x.device)
    part = new((m, hc * spb, np_), torch.float32)
    ss = new((m, hc * spb), torch.float32)
    rstd = new((m, hc), torch.float32)
    t = new((m, r), x.dtype)
    g = new((m, hc), torch.float32) if ni else None
    out = new((m, hs), x.dtype)
    if pending is not None:
        h, y, gp = pending
        assert h.shape == x.shape and y.shape == (m, hs) and gp.shape == (m, hc)
        assert h.stride(-1) == 1 and y.stride(-1) == 1 and gp.is_contiguous()
    else:
        h, y, gp = x, x, ss
    # Not at module level: other platforms import this file, and their Triton may not
    # have the gfx1250 backend.
    from sglang.kernels.ops.gemm.hc_mix_opt_prefill_gluon import launch_down, launch_up

    launch_down(
        h,
        y,
        gp,
        x,
        w_down,
        inject_weight,
        norm_weight,
        part,
        ss,
        hc=hc,
        hs=hs,
        n1=n1,
        n2=n2,
        spb=spb,
        pending=pending is not None,
        block_m=down_m,
        block_k=block_k,
        num_buffers=_NUM_BUFFERS,
    )
    red_m, red_r = 8 if spb == 4 else 16, 64
    _hc_prefill_reduce_kernel[(triton.cdiv(m, red_m), r // red_r + 1)](
        part,
        ss,
        t,
        g if ni else part,
        rstd,
        m,
        1.0 / hc,
        eps,
        HC=hc,
        HS=hs,
        R=r,
        NI=ni,
        NP=np_,
        SPB=spb,
        BLOCK_M=red_m,
        BLOCK_R=red_r,
        num_warps=4,
    )
    up_m, up_j, up_warps = _up_tile(m)
    launch_up(
        t,
        w_up,
        x,
        norm_weight,
        rstd,
        out,
        hc=hc,
        hs=hs,
        block_m=up_m,
        block_j=up_j,
        block_r=_BLOCK_R,
        num_buffers=_NUM_BUFFERS,
        num_warps=up_warps,
    )
    return out, g
