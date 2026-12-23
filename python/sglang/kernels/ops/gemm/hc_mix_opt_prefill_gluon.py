"""Gluon (gfx1250) kernels of ``hc_mix_opt_prefill``: the down and up projections, their
operands streamed into LDS by the Tensor Data Mover while the chunk before is computed."""

from __future__ import annotations

from functools import lru_cache

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

_NI_PAD = 16  # Narrowest WMMA tile; holds the inject columns of every branch.


@gluon.jit
def _sigmoid(x):
    # 1 / d as rsqrt(d * d): the division expands to a scaled sequence per element.
    d = 1.0 + ttgl.exp2(x * -1.4426950408889634)
    return ttgl.rsqrt(d * d)


@gluon.jit
def _down_chunk(
    x_buf,
    y_buf,
    w1_buf,
    w2_buf,
    k,
    gate,
    mask_m,
    offs_m,
    norm_w_ptr,
    w_inject_ptr,
    x_ptr,
    stride_x,
    acc1,
    acc2,
    acc_i,
    ss,
    K: ttgl.constexpr,
    N2: ttgl.constexpr,
    NI: ttgl.constexpr,
    PENDING: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_K: ttgl.constexpr,
    BLK: ttgl.constexpr,
    ACC: ttgl.constexpr,
    ACC_I: ttgl.constexpr,
):
    """Combine, square sum, norm weight and WMMAs of one K chunk that is in LDS."""
    dt: ttgl.constexpr = norm_w_ptr.dtype.element_ty
    offs_k = ttgl.arange(0, BLOCK_K, layout=ttgl.SliceLayout(0, BLK))
    x = x_buf.load(layout=BLK)
    norm_w = ttgl.load(norm_w_ptr + k + offs_k).to(ttgl.float32)
    if PENDING:
        y = y_buf.load(layout=BLK)
        x = (x.to(ttgl.float32) + gate[:, None] * y.to(ttgl.float32)).to(dt)
        cdna5.buffer_store(
            x,
            x_ptr + k,
            (offs_m * stride_x)[:, None] + offs_k[None, :],
            mask=mask_m[:, None],
        )
    xf = x.to(ttgl.float32)
    ss += ttgl.sum(xf * xf, axis=1)
    x_buf.store((xf * (1.0 + norm_w)[None, :]).to(dt))
    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    if NI > 0:
        OPA_I: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC_I, 8)
        OPB_I: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC_I, 8)
        ki = ttgl.arange(0, BLOCK_K, layout=ttgl.SliceLayout(1, OPB_I))
        ni = ttgl.arange(0, acc_i.shape[1], layout=ttgl.SliceLayout(0, OPB_I))
        w_i = ttgl.load(
            w_inject_ptr + k + ki[:, None] + ni[None, :] * K,
            mask=(ni < NI)[None, :],
            other=0.0,
        )
    a = x_buf.load(layout=OPA)
    if NI > 0:
        a_i = x_buf.load(layout=OPA_I)
    b1 = w1_buf.permute([1, 0]).load(layout=OPB)
    if N2 > 0:
        b2 = w2_buf.permute([1, 0]).load(layout=OPB)
    if BLOCK_M > 32:
        # The scheduler may not move the loads past it: next to their products, a wave
        # would wait for LDS every four products. The loads' order matters for a 128-row
        # block: it just fits the registers.
        ttgl.barrier()
    acc1 = cdna5.wmma(a, b1, acc1)
    if N2 > 0:
        acc2 = cdna5.wmma(a, b2, acc2)
    if NI > 0:
        acc_i = cdna5.wmma(a_i, w_i, acc_i)
    return acc1, acc2, acc_i, ss


@gluon.jit
def _store_partials(
    ptr,
    acc,
    m0,
    num_rows,
    stride,
    num_cols,
    BLOCK_M: ttgl.constexpr,
    BLOCK_N: ttgl.constexpr,
    ACC: ttgl.constexpr,
):
    offs_m = ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, ACC))
    offs_n = ttgl.arange(0, BLOCK_N, layout=ttgl.SliceLayout(0, ACC))
    cdna5.buffer_store(
        acc,
        ptr,
        (offs_m * stride)[:, None] + offs_n[None, :],
        mask=(m0 + offs_m < num_rows)[:, None] & (offs_n < num_cols)[None, :],
    )


@gluon.jit
def _hc_prefill_down_kernel(
    h_ptr,
    y_ptr,
    g_ptr,
    x_ptr,
    w_down_ptr,
    w_inject_ptr,
    norm_w_ptr,
    part_ptr,
    ss_ptr,
    num_rows,
    stride_h,
    stride_y,
    stride_x,
    inv_hc,
    K: ttgl.constexpr,
    HS: ttgl.constexpr,
    HC: ttgl.constexpr,
    R: ttgl.constexpr,
    N1: ttgl.constexpr,
    N2: ttgl.constexpr,
    NI: ttgl.constexpr,
    NI_PAD: ttgl.constexpr,
    NP: ttgl.constexpr,
    SPB: ttgl.constexpr,
    PENDING: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_K: ttgl.constexpr,
    NUM_BUFFERS: ttgl.constexpr,
    X_SMEM: ttgl.constexpr,
    W1_SMEM: ttgl.constexpr,
    W2_SMEM: ttgl.constexpr,
    BLK: ttgl.constexpr,
    ACC: ttgl.constexpr,
    ACC_I: ttgl.constexpr,
):
    """part[m, s, :] = (x * (1 + w))[m, split s] @ [w_down, w_inject].T of that split and
    ss[m, s] = sum(x[m, split s]^2), split s = s % SPB of branch s // SPB."""
    KS: ttgl.constexpr = HS // SPB
    NUM_K: ttgl.constexpr = KS // BLOCK_K
    LAST: ttgl.constexpr = NUM_BUFFERS - 1
    COPIES: ttgl.constexpr = 2 + (1 if PENDING else 0) + (1 if N2 > 0 else 0)
    dt: ttgl.constexpr = h_ptr.dtype.element_ty
    m0 = ttgl.program_id(0) * BLOCK_M
    s = ttgl.program_id(1)
    c = s // SPB
    k0 = s * KS
    m64 = m0.to(ttgl.int64)
    ROWS: ttgl.constexpr = ttgl.SliceLayout(1, BLK)
    offs_m = ttgl.arange(0, BLOCK_M, layout=ROWS)
    mask_m = m0 + offs_m < num_rows

    x_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, BLOCK_M, BLOCK_K], X_SMEM)
    w1_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, N1, BLOCK_K], W1_SMEM)
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=h_ptr + m64 * stride_h + k0,
        shape=(num_rows - m0, KS),
        strides=(stride_h, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=X_SMEM,
    )
    w1_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_down_ptr + k0,
        shape=(N1, KS),
        strides=(K, 1),
        block_shape=(N1, BLOCK_K),
        layout=W1_SMEM,
    )
    if N2 > 0:
        w2_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, N2, BLOCK_K], W2_SMEM)
        w2_desc = cdna5.tdm.make_tensor_descriptor(
            base=w_down_ptr + N1 * K + k0,
            shape=(N2, KS),
            strides=(K, 1),
            block_shape=(N2, BLOCK_K),
            layout=W2_SMEM,
        )
    else:
        w2_buf = w1_buf
    if PENDING:
        y_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, BLOCK_M, BLOCK_K], X_SMEM)
        y_desc = cdna5.tdm.make_tensor_descriptor(
            base=y_ptr + m64 * stride_y + (k0 - c * HS),
            shape=(num_rows - m0, KS),
            strides=(stride_y, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=X_SMEM,
        )
        g = ttgl.load(g_ptr + (m0 + offs_m) * HC + c, mask=mask_m, other=0.0)
        gate = 2.0 * _sigmoid(g * inv_hc)
    else:
        y_buf = x_buf
        gate = ttgl.zeros([BLOCK_M], ttgl.float32, ROWS)

    acc1 = ttgl.zeros([BLOCK_M, N1], ttgl.float32, ACC)
    acc2 = ttgl.zeros([BLOCK_M, max(N2, 16)], ttgl.float32, ACC)
    acc_i = ttgl.zeros([BLOCK_M, NI_PAD], ttgl.float32, ACC_I)
    ss = ttgl.zeros([BLOCK_M], ttgl.float32, ROWS)
    x_out = x_ptr + m64 * stride_x + k0
    norm_w = norm_w_ptr + k0
    w_inject = w_inject_ptr + k0
    for i in ttgl.static_range(LAST):
        cdna5.tdm.async_load(x_desc, [0, i * BLOCK_K], x_buf.index(i))
        if PENDING:
            cdna5.tdm.async_load(y_desc, [0, i * BLOCK_K], y_buf.index(i))
        cdna5.tdm.async_load(w1_desc, [0, i * BLOCK_K], w1_buf.index(i))
        if N2 > 0:
            cdna5.tdm.async_load(w2_desc, [0, i * BLOCK_K], w2_buf.index(i))
    for i in range(NUM_K - LAST):
        nxt = i + LAST
        b = nxt % NUM_BUFFERS
        cdna5.tdm.async_load(x_desc, [0, nxt * BLOCK_K], x_buf.index(b))
        if PENDING:
            cdna5.tdm.async_load(y_desc, [0, nxt * BLOCK_K], y_buf.index(b))
        cdna5.tdm.async_load(w1_desc, [0, nxt * BLOCK_K], w1_buf.index(b))
        if N2 > 0:
            cdna5.tdm.async_load(w2_desc, [0, nxt * BLOCK_K], w2_buf.index(b))
        cdna5.tdm.async_wait(LAST * COPIES)
        b = i % NUM_BUFFERS
        acc1, acc2, acc_i, ss = _down_chunk(
            x_buf.index(b),
            y_buf.index(b),
            w1_buf.index(b),
            w2_buf.index(b),
            i * BLOCK_K,
            gate,
            mask_m,
            offs_m,
            norm_w,
            w_inject,
            x_out,
            stride_x,
            acc1,
            acc2,
            acc_i,
            ss,
            K,
            N2,
            NI,
            PENDING,
            BLOCK_M,
            BLOCK_K,
            BLK,
            ACC,
            ACC_I,
        )
    for j in ttgl.static_range(LAST):
        cdna5.tdm.async_wait((LAST - 1 - j) * COPIES)
        acc1, acc2, acc_i, ss = _down_chunk(
            x_buf.index((NUM_K - LAST + j) % NUM_BUFFERS),
            y_buf.index((NUM_K - LAST + j) % NUM_BUFFERS),
            w1_buf.index((NUM_K - LAST + j) % NUM_BUFFERS),
            w2_buf.index((NUM_K - LAST + j) % NUM_BUFFERS),
            (NUM_K - LAST + j) * BLOCK_K,
            gate,
            mask_m,
            offs_m,
            norm_w,
            w_inject,
            x_out,
            stride_x,
            acc1,
            acc2,
            acc_i,
            ss,
            K,
            N2,
            NI,
            PENDING,
            BLOCK_M,
            BLOCK_K,
            BLK,
            ACC,
            ACC_I,
        )

    S: ttgl.constexpr = HC * SPB
    ttgl.store(ss_ptr + (m0 + offs_m) * S + s, ss, mask=mask_m)
    part = part_ptr + (m64 * S + s) * NP
    _store_partials(part, acc1, m0, num_rows, S * NP, N1, BLOCK_M, N1, ACC)
    if N2 > 0:
        _store_partials(part + N1, acc2, m0, num_rows, S * NP, N2, BLOCK_M, N2, ACC)
    if NI > 0:
        _store_partials(
            part + R, acc_i, m0, num_rows, S * NP, NI, BLOCK_M, NI_PAD, ACC_I
        )


@gluon.jit
def _gated_branch(acc, x_buf, norm_w_ptr, rstd_ptr, mask_m, offs_m, offs_j):
    """sigmoid(acc) * normed residual of one branch, in the accumulator's layout."""
    ACC: ttgl.constexpr = acc.type.layout
    rstd = ttgl.load(rstd_ptr + offs_m, mask=mask_m, other=0.0)
    norm_w = 1.0 + ttgl.load(norm_w_ptr + offs_j).to(ttgl.float32)
    x = x_buf.load(layout=ACC).to(ttgl.float32)
    return _sigmoid(acc) * (x * norm_w[None, :]) * rstd[:, None]


@gluon.jit
def _hc_prefill_up_kernel(
    t_ptr,
    w_up_ptr,
    x_ptr,
    norm_w_ptr,
    rstd_ptr,
    out_ptr,
    num_rows,
    stride_x,
    stride_out,
    inv_hc,
    HC: ttgl.constexpr,
    HS: ttgl.constexpr,
    R: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_J: ttgl.constexpr,
    BLOCK_R: ttgl.constexpr,
    NUM_BUFFERS: ttgl.constexpr,
    T_SMEM: ttgl.constexpr,
    W_SMEM: ttgl.constexpr,
    X_SMEM: ttgl.constexpr,
    ACC: ttgl.constexpr,
):
    """out[m, j] = mean_c sigmoid(t[m] . w_up[c * HS + j]) * normed[m, c * HS + j]"""
    ttgl.static_assert(HC == 2 or HC == 4, "one accumulator per branch, written out")
    NUM_R: ttgl.constexpr = R // BLOCK_R
    dt: ttgl.constexpr = x_ptr.dtype.element_ty
    m0 = ttgl.program_id(0) * BLOCK_M
    j0 = ttgl.program_id(1) * BLOCK_J
    m64 = m0.to(ttgl.int64)
    t_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, BLOCK_M, BLOCK_R], T_SMEM)
    w_buf = ttgl.allocate_shared_memory(dt, [NUM_BUFFERS, HC, BLOCK_J, BLOCK_R], W_SMEM)
    x_buf = ttgl.allocate_shared_memory(dt, [HC, BLOCK_M, BLOCK_J], X_SMEM)
    t_desc = cdna5.tdm.make_tensor_descriptor(
        base=t_ptr + m64 * R,
        shape=(num_rows - m0, R),
        strides=(R, 1),
        block_shape=(BLOCK_M, BLOCK_R),
        layout=T_SMEM,
    )
    w_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_up_ptr + j0 * R,
        shape=(HC, BLOCK_J, R),
        strides=(HS * R, R, 1),
        block_shape=(HC, BLOCK_J, BLOCK_R),
        layout=W_SMEM,
    )
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=x_ptr + m64 * stride_x + j0,
        shape=(HC, num_rows - m0, BLOCK_J),
        strides=(HS, stride_x, 1),
        block_shape=(HC, BLOCK_M, BLOCK_J),
        layout=X_SMEM,
    )
    # The first NUM_BUFFERS chunks, then the residual, then the rest as buffers come free.
    for i in ttgl.static_range(min(NUM_BUFFERS, NUM_R)):
        cdna5.tdm.async_load(t_desc, [0, i * BLOCK_R], t_buf.index(i))
        cdna5.tdm.async_load(w_desc, [0, 0, i * BLOCK_R], w_buf.index(i))
    cdna5.tdm.async_load(x_desc, [0, 0, 0], x_buf)

    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    acc0 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
    acc1 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
    acc2 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
    acc3 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
    for i in ttgl.static_range(NUM_R):
        # Copies complete in order: two for every later chunk, and the residual's.
        if i < NUM_BUFFERS:
            cdna5.tdm.async_wait((min(i + NUM_BUFFERS, NUM_R) - 1 - i) * 2 + 1)
        else:
            cdna5.tdm.async_wait((min(i + NUM_BUFFERS, NUM_R) - 1 - i) * 2)
        a = t_buf.index(i % NUM_BUFFERS).load(layout=OPA)
        w = w_buf.index(i % NUM_BUFFERS).reshape([HC * BLOCK_J, BLOCK_R])
        b0 = w.slice(0 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB)
        b1 = w.slice(1 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB)
        if HC == 4:
            b2 = w.slice(2 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB)
            b3 = w.slice(3 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB)
        if i + NUM_BUFFERS < NUM_R:
            r0 = (i + NUM_BUFFERS) * BLOCK_R
            cdna5.tdm.async_load(t_desc, [0, r0], t_buf.index(i % NUM_BUFFERS))
            cdna5.tdm.async_load(w_desc, [0, 0, r0], w_buf.index(i % NUM_BUFFERS))
        acc0 = cdna5.wmma(a, b0, acc0)
        acc1 = cdna5.wmma(a, b1, acc1)
        if HC == 4:
            acc2 = cdna5.wmma(a, b2, acc2)
            acc3 = cdna5.wmma(a, b3, acc3)
    cdna5.tdm.async_wait(0)

    offs_m = ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, ACC))
    offs_j = ttgl.arange(0, BLOCK_J, layout=ttgl.SliceLayout(0, ACC))
    mask_m = m0 + offs_m < num_rows
    x = x_buf.reshape([HC * BLOCK_M, BLOCK_J])
    nw = norm_w_ptr + j0
    rs = rstd_ptr + m0 * HC
    mr = offs_m * HC
    out = _gated_branch(acc0, x.slice(0, BLOCK_M), nw, rs, mask_m, mr, offs_j)
    out += _gated_branch(
        acc1, x.slice(BLOCK_M, BLOCK_M), nw + HS, rs + 1, mask_m, mr, offs_j
    )
    if HC == 4:
        out += _gated_branch(
            acc2, x.slice(2 * BLOCK_M, BLOCK_M), nw + 2 * HS, rs + 2, mask_m, mr, offs_j
        )
        out += _gated_branch(
            acc3, x.slice(3 * BLOCK_M, BLOCK_M), nw + 3 * HS, rs + 3, mask_m, mr, offs_j
        )
    cdna5.buffer_store(
        (out * inv_hc).to(out_ptr.dtype.element_ty),
        out_ptr + m64 * stride_out + j0,
        (offs_m * stride_out)[:, None] + offs_j[None, :],
        mask=mask_m[:, None],
    )


def _smem(*shape: int):
    """Rows of the tile a few elements out of step, so that a wave's lanes hit
    different LDS banks."""
    order = list(range(len(shape)))[::-1]
    return ttgl.PaddedSharedLayout.with_identity_for([[shape[-1], 8]], shape, order)


def _wmma_layout(bases: list):
    return ttgl.amd.AMDWMMALayout(3, True, bases, [], [16, 16, 32])


def _warps_over(axis: int, warps: int) -> list:
    """Warp bases that walk the 16-wide WMMA tiles of one axis."""
    unit = (lambda i: [i, 0]) if axis == 0 else (lambda i: [0, i])
    return [unit(1 << b) for b in range(warps.bit_length() - 1)]


# Building layouts takes longer than launching with them: an eager prefill makes each once.
@lru_cache(maxsize=None)
def _down_layouts(block_m: int, block_k: int, n1: int, n2: int, warps: int) -> dict:
    lanes_k = block_k // 8
    return dict(
        X_SMEM=_smem(block_m, block_k),
        W1_SMEM=_smem(n1, block_k),
        W2_SMEM=_smem(max(n2, 1), block_k),
        BLK=ttgl.BlockedLayout([1, 8], [32 // lanes_k, lanes_k], [warps, 1], [1, 0]),
        # Four warps along N, the rest along M; the inject columns over all rows' warps.
        ACC=_wmma_layout(_warps_over(1, 4) + _warps_over(0, warps // 4)),
        ACC_I=_wmma_layout(
            (_warps_over(0, min(warps, block_m // 16)) + [[0, 0]] * 3)[:3]
        ),
    )


@lru_cache(maxsize=None)
def _up_layouts(block_m: int, block_j: int, block_r: int, hc: int, warps: int) -> dict:
    warps_j = min(4, block_j // 16)
    return dict(
        T_SMEM=_smem(block_m, block_r),
        W_SMEM=_smem(hc, block_j, block_r),
        X_SMEM=_smem(hc, block_m, block_j),
        ACC=_wmma_layout(_warps_over(1, warps_j) + _warps_over(0, warps // warps_j)),
    )


def launch_down(
    h,
    y,
    g,
    x,
    w_down,
    w_inject,
    norm_weight,
    part,
    ss,
    *,
    hc: int,
    hs: int,
    n1: int,
    n2: int,
    spb: int,
    pending: bool,
    block_m: int,
    block_k: int,
    num_buffers: int,
):
    """part [rows, hc * spb, rank (+ hc)] and ss [rows, hc * spb]; ``w_inject`` may be None."""
    rows = x.shape[0]
    ni = 0 if w_inject is None else hc
    warps = 8
    _hc_prefill_down_kernel[(triton.cdiv(rows, block_m), hc * spb)](
        h,
        y,
        g,
        x,
        w_down,
        w_down if w_inject is None else w_inject,
        norm_weight,
        part,
        ss,
        rows,
        h.stride(0),
        y.stride(0),
        x.stride(0),
        1.0 / hc,
        K=hc * hs,
        HS=hs,
        HC=hc,
        R=n1 + n2,
        N1=n1,
        N2=n2,
        NI=ni,
        NI_PAD=_NI_PAD,
        NP=n1 + n2 + ni,
        SPB=spb,
        PENDING=pending,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        NUM_BUFFERS=num_buffers,
        **_down_layouts(block_m, block_k, n1, n2, warps),
        num_warps=warps,
    )


def launch_up(
    t,
    w_up,
    x,
    norm_weight,
    rstd,
    out,
    *,
    hc: int,
    hs: int,
    block_m: int,
    block_j: int,
    block_r: int,
    num_buffers: int,
    num_warps: int,
):
    rows, r = t.shape
    _hc_prefill_up_kernel[(triton.cdiv(rows, block_m), hs // block_j)](
        t,
        w_up,
        x,
        norm_weight,
        rstd,
        out,
        rows,
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        R=r,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=block_r,
        NUM_BUFFERS=num_buffers,
        **_up_layouts(block_m, block_j, block_r, hc, num_warps),
        num_warps=num_warps,
    )
