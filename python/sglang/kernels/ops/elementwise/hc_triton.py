"""Triton HC kernels that GatedResidual selects on HIP.

``hc_combine_norm``: the combine fused with the next sublayer's per-branch
norm. The CUDA decode specialization (``hc_combine_decode``) needs Blackwell
and 2560-wide branches; this kernel covers any power-of-two branch width. One
program per (row, branch): the branch's gate is its own dot product over the
whole normed row, so programs never exchange partial sums.

``hc_mix_prefill``: the low-rank mix at prefill sizes, a BLAS down projection
and one kernel for the up projection with the gate and the branch mean in its
epilogue, so the [rows, HC * HS] gate never reaches memory.

``hc_mix_prefill_gfx1250`` + ``hc_combine_parts``: the same mix on gfx1250, whose
up kernel also sums the combine's inject dots over the columns it holds anyway, and
the combine (with the next sublayer's norm) from those partial sums. The combine
then reads the residual once and never the normed residual.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hc_combine_norm_kernel(
    block,
    residual,
    normed,
    inject_weight,
    norm_weight,
    combined,
    normalized,
    s_block,
    s_residual,
    s_normed,
    s_combined,
    s_normalized,
    eps,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    offs = tl.arange(0, HS)
    logit = 0.0
    for b in tl.static_range(HC):
        x = tl.load(normed + row * s_normed + b * HS + offs).to(tl.float32)
        w = tl.load(inject_weight + branch * (HC * HS) + b * HS + offs).to(tl.float32)
        logit += tl.sum(x * w, axis=0)
    gate = 2.0 * tl.sigmoid(logit * inv_hc)
    y = tl.load(block + row * s_block + offs).to(tl.float32)
    r = tl.load(residual + row * s_residual + branch * HS + offs).to(tl.float32)
    # The combine's BF16 result is what the next sublayer reads; normalize that.
    mixed = (r + gate * y).to(combined.dtype.element_ty)
    tl.store(combined + row * s_combined + branch * HS + offs, mixed)
    mixed = mixed.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) / HS + eps)
    nw = tl.load(norm_weight + branch * HS + offs).to(tl.float32)
    tl.store(
        normalized + row * s_normalized + branch * HS + offs,
        (mixed * inv_rms * (1.0 + nw)).to(normalized.dtype.element_ty),
    )


def hc_combine_norm_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    hidden_size: int,
) -> bool:
    return (
        hidden_size >= 64
        and hidden_size & (hidden_size - 1) == 0
        and block_output.dtype == residual.dtype == normed_residual.dtype
        and block_output.dtype in (torch.bfloat16, torch.float16)
        and block_output.ndim == 2
        and residual.ndim == 2
        and normed_residual.ndim == 2
        and block_output.stride(-1) == 1
        and residual.stride(-1) == 1
        and normed_residual.stride(-1) == 1
    )


def hc_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``combined = residual + 2 sigmoid(normed_residual @ inject_weight.T / hc)
    * block_output`` per branch, and that result's per-branch Gemma RMSNorm.

    Matches ``GatedResidual.combine`` followed by
    ``GroupedGemmaRMSNorm(group_size=hidden_size)``, both accumulated in fp32."""
    rows = residual.shape[0]
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    if rows == 0:
        return combined, normalized
    _hc_combine_norm_kernel[(rows, hc_count)](
        block_output,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        combined,
        normalized,
        block_output.stride(0),
        residual.stride(0),
        normed_residual.stride(0),
        combined.stride(0),
        normalized.stride(0),
        eps,
        1.0 / hc_count,
        HC=hc_count,
        HS=hidden_size,
        num_warps=8 if hidden_size >= 2048 else 4,
    )
    return combined, normalized


@triton.jit
def _hc_mix_up_kernel(
    lowrank_act,
    w_up,
    x,
    out,
    n_rows,
    s_act,
    s_up,
    s_x,
    s_out,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """out[m, j] = mean_c sigmoid(lowrank_act[m] . w_up[c * HS + j]) * x[m, c * HS + j]"""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_J + tl.arange(0, BLOCK_J)
    row_mask = (rows < n_rows)[:, None]
    rows = rows.to(tl.int64)
    acc = tl.zeros([BLOCK_M, BLOCK_J], tl.float32)
    for c in tl.static_range(HC):
        logits = tl.zeros([BLOCK_M, BLOCK_J], tl.float32)
        for r0 in tl.static_range(0, LOWRANK, BLOCK_R):
            rr = r0 + tl.arange(0, BLOCK_R)
            a = tl.load(
                lowrank_act + rows[:, None] * s_act + rr[None, :],
                mask=row_mask,
                other=0.0,
            )
            b = tl.load(w_up + (c * HS + cols)[None, :] * s_up + rr[:, None])
            logits = tl.dot(a, b, logits)
        xx = tl.load(
            x + rows[:, None] * s_x + c * HS + cols[None, :], mask=row_mask, other=0.0
        )
        acc += tl.sigmoid(logits) * xx.to(tl.float32)
    tl.store(
        out + rows[:, None] * s_out + cols[None, :],
        (acc * inv_hc).to(out.dtype.element_ty),
        mask=row_mask,
    )


@triton.jit
def _hc_mix_up_branches_kernel(
    lowrank_act,
    w_up,
    x,
    out,
    inject,
    parts,
    n_rows,
    s_act,
    s_up,
    s_x,
    s_out,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    INJECT: tl.constexpr,
):
    """``_hc_mix_up_kernel`` with all HC branches in one [BLOCK_M, HC * BLOCK_J]
    accumulator, so each lowrank_act chunk is loaded once rather than per branch.
    With INJECT, also this column block's share of the combine's inject dots:
    parts[j_block, m, c] = sum_{b, j} x[m, b * HS + j] * inject[c, b * HS + j]"""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_J + tl.arange(0, BLOCK_J)
    row_mask = rows < n_rows
    rows = rows.to(tl.int64)
    offs_c = tl.arange(0, HC)
    up_rows = tl.reshape(offs_c[:, None] * HS + cols[None, :], (HC * BLOCK_J,))
    logits = tl.zeros([BLOCK_M, HC * BLOCK_J], tl.float32)
    # A rolled loop: fully unrolled it runs ~20% slower on gfx1250.
    for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=1):
        rr = r0 + tl.arange(0, BLOCK_R)
        a = tl.load(
            lowrank_act + rows[:, None] * s_act + rr[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        b = tl.load(w_up + up_rows[:, None] * s_up + rr[None, :])
        logits = tl.dot(a, tl.trans(b), logits)
    gate = tl.sigmoid(tl.reshape(logits, (BLOCK_M, HC, BLOCK_J)))
    xx = tl.load(
        x
        + rows[:, None, None] * s_x
        + offs_c[None, :, None] * HS
        + cols[None, None, :],
        mask=row_mask[:, None, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out + rows[:, None] * s_out + cols[None, :],
        (tl.sum(gate * xx, axis=1) * inv_hc).to(out.dtype.element_ty),
        mask=row_mask[:, None],
    )
    if INJECT:
        # x once more, as [BLOCK_M, HC * BLOCK_J] (an L2 hit), for one matrix product
        # with the inject rows, padded to 16, the narrowest tile the instruction takes.
        offs_i = tl.arange(0, 16)
        x2 = tl.load(
            x + rows[:, None] * s_x + up_rows[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        wi = tl.load(
            inject + offs_i[None, :] * (HC * HS) + up_rows[:, None],
            mask=(offs_i < HC)[None, :],
            other=0.0,
        )
        tl.store(
            parts + (tl.program_id(1) * n_rows + rows[:, None]) * HC + offs_i[None, :],
            tl.dot(x2, wi),
            mask=row_mask[:, None] & (offs_i < HC)[None, :],
        )


@triton.jit
def _combine_tile(r_ptrs, out_ptrs, mask, gate, y):
    r = tl.load(r_ptrs, mask=mask, other=0.0).to(tl.float32)
    mixed = (r + gate * y).to(out_ptrs.dtype.element_ty)
    tl.store(out_ptrs, mixed, mask=mask)
    # The combine's BF16 result is what the next sublayer reads; normalize that.
    return mixed.to(tl.float32)


@triton.jit
def _norm_tile(w_ptrs, out_ptrs, mask, inv_rms, x):
    w = tl.load(w_ptrs).to(tl.float32)
    normed = (x * inv_rms * (1.0 + w)).to(out_ptrs.dtype.element_ty)
    tl.store(out_ptrs, normed, mask=mask)


@triton.jit
def _hc_combine_parts_kernel(
    block,
    residual,
    parts,
    norm_weight,
    combined,
    normalized,
    n_rows,
    s_block,
    s_residual,
    s_parts_j,
    s_parts_row,
    s_combined,
    s_normalized,
    eps,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    HS_A: tl.constexpr,
    HS_B: tl.constexpr,
    NJ: tl.constexpr,
    NJ_P2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BRANCHES: tl.constexpr,
    NORM: tl.constexpr,
):
    """``_hc_combine_norm_kernel`` for BLOCK_M rows of BRANCHES branches per program,
    with the inject dots summed from the mix-up kernel's partials. A branch row is
    held as an HS_A and an HS_B wide tile (HS_A + HS_B == HS, both powers of two)."""
    SPLIT: tl.constexpr = HC // BRANCHES
    pid = tl.program_id(0)
    rows = (pid // SPLIT) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = (rows < n_rows)[:, None]
    rows = rows.to(tl.int64)[:, None]
    offs_p = tl.arange(0, NJ_P2)[None, :]
    offs_a = tl.arange(0, HS_A)[None, :]
    if HS_B > 0:
        offs_b = HS_A + tl.arange(0, HS_B)[None, :]
    for i in tl.static_range(BRANCHES):
        c = (pid % SPLIT) * BRANCHES + i
        p = tl.load(
            parts + offs_p * s_parts_j + rows * s_parts_row + c,
            mask=mask & (offs_p < NJ),
            other=0.0,
        )
        gate = (2.0 * tl.sigmoid(tl.sum(p, axis=1) * inv_hc))[:, None]
        y = block + rows * s_block
        r = rows * s_residual + c * HS
        out = combined + rows * s_combined + c * HS
        # The block output is loaded once, each tile right before its use: 14 vs 18 us
        # at 2048 rows for a load before the gate, which holds more registers.
        if i == 0:
            ya = tl.load(y + offs_a, mask=mask, other=0.0).to(tl.float32)
        xa = _combine_tile(residual + r + offs_a, out + offs_a, mask, gate, ya)
        if HS_B > 0:
            if i == 0:
                yb = tl.load(y + offs_b, mask=mask, other=0.0).to(tl.float32)
            xb = _combine_tile(residual + r + offs_b, out + offs_b, mask, gate, yb)
        if NORM:
            sumsq = tl.sum(xa * xa, axis=1)
            if HS_B > 0:
                sumsq += tl.sum(xb * xb, axis=1)
            inv_rms = tl.rsqrt(sumsq / HS + eps)[:, None]
            w = norm_weight + c * HS
            out = normalized + rows * s_normalized + c * HS
            _norm_tile(w + offs_a, out + offs_a, mask, inv_rms, xa)
            if HS_B > 0:
                _norm_tile(w + offs_b, out + offs_b, mask, inv_rms, xb)


# With the norm, one program per row block and branch below this: 2048 rows make only
# 256 blocks of 8 for MI455X's 256 WGPs (13.8 vs 19.3 us). No clear winner above.
_COMBINE_BRANCH_MAX_ROWS = 3000


def hc_combine_parts_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    parts: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    rows = residual.shape[0]
    return (
        block_output.dtype == residual.dtype
        and block_output.dtype in (torch.bfloat16, torch.float16)
        and block_output.shape == (rows, hidden_size)
        and residual.shape == (rows, hc_count * hidden_size)
        and parts.dtype == torch.float32
        and parts.shape == (hidden_size // _UP_BLOCK_J, rows, hc_count)
        and block_output.stride(-1) == 1
        and residual.stride(-1) == 1
        and parts.stride(-1) == 1
        and hidden_size.bit_count() <= 2
    )


def hc_combine_parts(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    parts: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    norm_weight: torch.Tensor | None = None,
    eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``hc_combine_norm`` with the inject dots given as ``hc_mix_prefill_gfx1250``'s
    [column blocks, rows, hc] partial sums. Without ``norm_weight``, only the combine."""
    rows = residual.shape[0]
    norm = norm_weight is not None
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual) if norm else None
    if rows == 0:
        return combined, normalized
    block_m, num_warps = (8, 8) if norm else (2, 4)
    branches = 1 if norm and rows < _COMBINE_BRANCH_MAX_ROWS else hc_count
    hs_a = 1 << (hidden_size.bit_length() - 1)
    _hc_combine_parts_kernel[(triton.cdiv(rows, block_m) * (hc_count // branches),)](
        block_output,
        residual,
        parts,
        norm_weight,
        combined,
        normalized,
        rows,
        block_output.stride(0),
        residual.stride(0),
        parts.stride(0),
        parts.stride(1),
        combined.stride(0),
        normalized.stride(0) if norm else 0,
        eps,
        1.0 / hc_count,
        HC=hc_count,
        HS=hidden_size,
        HS_A=hs_a,
        HS_B=hidden_size - hs_a,
        NJ=parts.shape[0],
        NJ_P2=triton.next_power_of_2(parts.shape[0]),
        BLOCK_M=block_m,
        BRANCHES=branches,
        NORM=norm,
        num_warps=num_warps,
    )
    return combined, normalized


def _is_gfx1250() -> bool:
    from sglang.kernels.arch import current_arch

    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx1250"


def hc_mix_prefill_supported(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> bool:
    lowrank = w_down.shape[0]
    gfx1250 = _is_gfx1250()
    return (
        x.ndim == 2
        and x.stride(-1) == 1
        and x.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == w_up.dtype == x.dtype
        and w_up.shape == (hc * hs, lowrank)
        and w_up.stride(-1) == 1
        and hs % 64 == 0
        and lowrank % (64 if gfx1250 else 128) == 0
        and (not gfx1250 or hc & (hc - 1) == 0)
    )


# Columns per branch and program of gfx1250's up kernels, and per block of the inject
# partials.
_UP_BLOCK_J = 64


def _launch_up_branches(
    lowrank_act, w_up, x, out, hc, hs, inject_weight=None, parts=None
):
    rows, lowrank = lowrank_act.shape
    block_m = 64
    _hc_mix_up_branches_kernel[(triton.cdiv(rows, block_m), hs // _UP_BLOCK_J)](
        lowrank_act,
        w_up,
        x,
        out,
        inject_weight,
        parts,
        rows,
        lowrank_act.stride(0),
        w_up.stride(0),
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        LOWRANK=lowrank,
        BLOCK_M=block_m,
        BLOCK_J=_UP_BLOCK_J,
        BLOCK_R=64,
        INJECT=inject_weight is not None,
        num_warps=8,
    )


def hc_mix_prefill(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    """``GatedResidual._mix_compute`` for prefill-sized row counts."""
    lowrank_act = F.silu(F.linear(x, w_down).mul_(1.0 / hc))
    rows = x.shape[0]
    lowrank = w_down.shape[0]
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    if _is_gfx1250():
        # 274 vs 343 us for torch.compile at 16384 rows (K=10240, R=320) on MI455.
        _launch_up_branches(lowrank_act, w_up, x, out, hc, hs)
        return out
    block_m, block_j = 64, 64
    _hc_mix_up_kernel[(triton.cdiv(rows, block_m), hs // block_j)](
        lowrank_act,
        w_up,
        x,
        out,
        rows,
        lowrank_act.stride(0),
        w_up.stride(0),
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        LOWRANK=lowrank,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=128,
        num_warps=4,
        num_stages=1,
    )
    return out


# The Gluon up kernel gives each column block MI455X's 256 WGPs / (hs / 64) programs:
# slower than the Triton kernel at 2048 rows, faster from 3000.
_GLUON_UP_MIN_ROWS = 3000


def hc_mix_prefill_gfx1250_supported(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    inject_weight: torch.Tensor | None = None,
) -> bool:
    return (
        _is_gfx1250()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and hc_mix_prefill_supported(x, w_down, w_up, hc, hs)
        and w_up.is_contiguous()
        and (
            inject_weight is None
            or (
                hc <= 16
                and inject_weight.dtype == x.dtype
                and inject_weight.shape == (hc, hc * hs)
                and inject_weight.is_contiguous()
            )
        )
    )


def hc_mix_prefill_gfx1250(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    inject_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``hc_mix_prefill`` and, given ``inject_weight``, the inject dots
    ``x @ inject_weight.T`` as fp32 partial sums per 64 columns of the branches,
    [hs // 64, rows, hc], for ``hc_combine_parts``."""
    rows = x.shape[0]
    # 1 / hc is a power of two: scaling inside the GEMM rounds like scaling its BF16
    # result, one kernel fewer. With beta=0 the first operand is not read.
    lowrank_act = F.silu(
        torch.addmm(x.new_empty(()), x, w_down.t(), beta=0, alpha=1.0 / hc)
    )
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    parts = None
    if inject_weight is not None:
        parts = torch.empty(
            (hs // _UP_BLOCK_J, rows, hc), dtype=torch.float32, device=x.device
        )
    if rows >= _GLUON_UP_MIN_ROWS:
        from sglang.kernels.ops.gemm.hc_mix_gluon import (
            launch_up_prefill,
            up_prefill_supported,
        )

        if up_prefill_supported(x, w_up, hc):
            launch_up_prefill(lowrank_act, w_up, x, out, hc, hs, inject_weight, parts)
            return out, parts
    _launch_up_branches(lowrank_act, w_up, x, out, hc, hs, inject_weight, parts)
    return out, parts
