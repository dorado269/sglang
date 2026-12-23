"""Gluon (gfx1250) kernels of ``hc_mix_opt``: every operand reaches LDS through the Tensor
Data Mover before the program computes anything, so a program waits on memory once.

Triton places each load next to its first use and stages dot operands through LDS behind a
barrier; with the norm folded in, the down projection then waits on memory three to five
times per program (about 1 us each on gfx1250). Here the program issues TDM copies of all
of its tiles (weights, residual, norm weight, and with a pending combine the block output)
before it computes anything. The cold weights go last: TDM copies of a wave complete in
order, so the program waits for the activations first, combines and normalizes them (or
reduces the split partials) while the weights stream in, and then waits for the weights.

``launch_up_prefill`` is the up kernel of ``hc_triton.hc_mix_prefill_gfx1250`` for the largest
row counts, where keeping the weights in LDS across row blocks pays.
"""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

LOG2E = ttgl.constexpr(1.4426950408889634)


@gluon.jit
def _sigmoid(x):
    # exp2 and an approximate reciprocal (~1 fp32 ulp): the exact division costs a
    # div_scale / div_fmas / div_fixup sequence per element.
    return ttgl.fdiv(1.0, 1.0 + ttgl.exp2(-x * LOG2E), ieee_rounding=False)


@gluon.jit
def _issue_w(
    wd_desc, wi_desc, w_smem, nb, BLOCK_N: ttgl.constexpr, NB_DOWN: ttgl.constexpr
):
    # One copy per program: the down weights, or for the last N block the inject weights.
    if nb < NB_DOWN:
        cdna5.tdm.async_load(wd_desc, [0, nb * BLOCK_N, 0], w_smem)
    else:
        cdna5.tdm.async_load(wi_desc, [0, 0, 0], w_smem)


@gluon.jit
def _hcg_down_kernel(
    h_ptr,
    y_ptr,
    gp_ptr,
    hout_ptr,
    w_down_ptr,
    w_inject_ptr,
    norm_w_ptr,
    part_ptr,
    ss_ptr,
    num_rows,
    part_rows,
    stride_h,
    stride_y,
    stride_hout,
    inv_hc,
    K: ttgl.constexpr,
    HS: ttgl.constexpr,
    HC: ttgl.constexpr,
    R: ttgl.constexpr,
    NI: ttgl.constexpr,
    NI_ROWS: ttgl.constexpr,
    NB_DOWN: ttgl.constexpr,
    NP: ttgl.constexpr,
    SPB: ttgl.constexpr,
    PENDING: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    MR: ttgl.constexpr,
    BLOCK_N: ttgl.constexpr,
    BK: ttgl.constexpr,
    NUM_K_P2: ttgl.constexpr,
    X_SMEM: ttgl.constexpr,
    W_SMEM: ttgl.constexpr,
    X_SMEM_B: ttgl.constexpr,
    W_SMEM_B: ttgl.constexpr,
    V_SMEM: ttgl.constexpr,
    A_SMEM: ttgl.constexpr,
    BLK: ttgl.constexpr,
    ACC: ttgl.constexpr,
    BATCH: ttgl.constexpr,
    BLK3: ttgl.constexpr,
):
    KS: ttgl.constexpr = HS // SPB
    NUM_K: ttgl.constexpr = KS // BK
    dt: ttgl.constexpr = h_ptr.dtype.element_ty
    nb = ttgl.program_id(0)
    s = ttgl.program_id(1)
    mb = ttgl.program_id(2)
    branch = s // SPB
    k_base = s * KS
    m0 = mb * BLOCK_M

    # Two 3-D copies per operand, [chunk, row, BK] with NKA + NKB = NUM_K chunks (both powers
    # of two): the TDM queue keeps only about ten copies in flight, and padding the chunk count
    # to a power of two would cost LDS, i.e. programs per WGP.
    NKA: ttgl.constexpr = NUM_K_P2 if NUM_K_P2 == NUM_K else NUM_K_P2 // 2
    NKB: ttgl.constexpr = NUM_K - NKA
    x_a = ttgl.allocate_shared_memory(dt, [NKA, MR, BK], X_SMEM)
    w_a = ttgl.allocate_shared_memory(dt, [NKA, BLOCK_N, BK], W_SMEM)
    nw_a = ttgl.allocate_shared_memory(dt, [NKA, 1, BK], V_SMEM)
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=h_ptr + k_base,
        shape=(NUM_K, num_rows, BK),
        strides=(BK, stride_h, 1),
        block_shape=(NKA, MR, BK),
        layout=X_SMEM,
    )
    wd_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_down_ptr + k_base,
        shape=(NUM_K, R, BK),
        strides=(BK, K, 1),
        block_shape=(NKA, BLOCK_N, BK),
        layout=W_SMEM,
    )
    wi_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_inject_ptr + k_base,
        shape=(NUM_K, NI_ROWS, BK),
        strides=(BK, K, 1),
        block_shape=(NKA, BLOCK_N, BK),
        layout=W_SMEM,
    )
    nw_desc = cdna5.tdm.make_tensor_descriptor(
        base=norm_w_ptr + k_base,
        shape=(NUM_K, 1, BK),
        strides=(BK, BK, 1),
        block_shape=(NKA, 1, BK),
        layout=V_SMEM,
    )
    if NKB > 0:
        x_b = ttgl.allocate_shared_memory(dt, [NKB, MR, BK], X_SMEM_B)
        w_b = ttgl.allocate_shared_memory(dt, [NKB, BLOCK_N, BK], W_SMEM_B)
        nw_b = ttgl.allocate_shared_memory(dt, [NKB, 1, BK], V_SMEM)
        wd_desc_b = cdna5.tdm.make_tensor_descriptor(
            base=w_down_ptr + k_base + NKA * BK,
            shape=(NKB, R, BK),
            strides=(BK, K, 1),
            block_shape=(NKB, BLOCK_N, BK),
            layout=W_SMEM_B,
        )
        wi_desc_b = cdna5.tdm.make_tensor_descriptor(
            base=w_inject_ptr + k_base + NKA * BK,
            shape=(NKB, NI_ROWS, BK),
            strides=(BK, K, 1),
            block_shape=(NKB, BLOCK_N, BK),
            layout=W_SMEM_B,
        )
    # The activations go first and the cold weights last, so that the program can combine and
    # normalize while the weights stream in (TDM copies of a wave complete in order).
    cdna5.tdm.async_load(x_desc, [0, m0, 0], x_a)
    if not BATCH:
        cdna5.tdm.async_load(nw_desc, [0, 0, 0], nw_a)
    if NKB > 0:
        x_desc_b = cdna5.tdm.make_tensor_descriptor(
            base=h_ptr + k_base + NKA * BK,
            shape=(NKB, num_rows, BK),
            strides=(BK, stride_h, 1),
            block_shape=(NKB, MR, BK),
            layout=X_SMEM_B,
        )
        nw_desc_b = cdna5.tdm.make_tensor_descriptor(
            base=norm_w_ptr + k_base + NKA * BK,
            shape=(NKB, 1, BK),
            strides=(BK, BK, 1),
            block_shape=(NKB, 1, BK),
            layout=V_SMEM,
        )
        cdna5.tdm.async_load(x_desc_b, [0, m0, 0], x_b)
        if not BATCH:
            cdna5.tdm.async_load(nw_desc_b, [0, 0, 0], nw_b)
    ROWS: ttgl.constexpr = ttgl.SliceLayout(1, BLK)
    COLS: ttgl.constexpr = ttgl.SliceLayout(0, BLK)
    # [chunk, row, column] tiles of the batched full-tile path.
    R3: ttgl.constexpr = ttgl.SliceLayout(0, ttgl.SliceLayout(2, BLK3))
    C3: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.SliceLayout(2, BLK3))
    K3: ttgl.constexpr = ttgl.SliceLayout(0, ttgl.SliceLayout(1, BLK3))
    if BATCH:
        offs_m = m0 + ttgl.arange(0, MR, layout=R3)
    else:
        offs_m = m0 + ttgl.arange(0, MR, layout=ROWS)
    mask_m = offs_m < num_rows
    if PENDING:
        y_base = y_ptr + (k_base - branch * HS)
        y_a = ttgl.allocate_shared_memory(dt, [NKA, MR, BK], X_SMEM)
        y_desc = cdna5.tdm.make_tensor_descriptor(
            base=y_base,
            shape=(NUM_K, num_rows, BK),
            strides=(BK, stride_y, 1),
            block_shape=(NKA, MR, BK),
            layout=X_SMEM,
        )
        cdna5.tdm.async_load(y_desc, [0, m0, 0], y_a)
        if NKB > 0:
            y_b = ttgl.allocate_shared_memory(dt, [NKB, MR, BK], X_SMEM_B)
            y_desc_b = cdna5.tdm.make_tensor_descriptor(
                base=y_base + NKA * BK,
                shape=(NKB, num_rows, BK),
                strides=(BK, stride_y, 1),
                block_shape=(NKB, MR, BK),
                layout=X_SMEM_B,
            )
            cdna5.tdm.async_load(y_desc_b, [0, m0, 0], y_b)
        gp = ttgl.load(gp_ptr + offs_m * HC + branch, mask=mask_m, other=0.0)
    if BATCH:
        # The norm weight (2.5 KB) through plain loads, already in the tile layout (two TDM
        # copies less to set up and issue).
        kn = ttgl.arange(0, BK, layout=K3)
        nwa3 = ttgl.load(
            norm_w_ptr
            + k_base
            + (ttgl.arange(0, NKA, layout=C3) * BK)[:, None, None]
            + kn[None, None, :]
        ).to(ttgl.float32)
        if NKB > 0:
            nwb3 = ttgl.load(
                norm_w_ptr
                + k_base
                + ((NKA + ttgl.arange(0, NKB, layout=C3)) * BK)[:, None, None]
                + kn[None, None, :]
            ).to(ttgl.float32)
    _issue_w(wd_desc, wi_desc, w_a, nb, BLOCK_N, NB_DOWN)
    if NKB > 0:
        _issue_w(wd_desc_b, wi_desc_b, w_b, nb, BLOCK_N, NB_DOWN)
        # Everything but the weight copies has arrived.
        cdna5.tdm.async_wait(2)
    else:
        cdna5.tdm.async_wait(1)

    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    acc = ttgl.zeros([BLOCK_M, BLOCK_N], ttgl.float32, ACC)
    if PENDING:
        gate = 2.0 * _sigmoid(gp * inv_hc)
    x_2a = x_a.reshape([NKA * MR, BK])
    w_2a = w_a.reshape([NKA * BLOCK_N, BK])
    if NKB > 0:
        x_2b = x_b.reshape([NKB * MR, BK])
        w_2b = w_b.reshape([NKB * BLOCK_N, BK])
    if BATCH:
        # Full tile (MR == BLOCK_M): every chunk at once as one [chunk, row, column] tile, one
        # LDS read and one in-place write (the per-chunk form puts a barrier pair after every
        # chunk, since the in-place writes and the next chunk's reads share an allocation).
        xa3 = x_a.load(layout=BLK3)
        if PENDING:
            ya3 = y_a.load(layout=BLK3)
            xa3 = (
                xa3.to(ttgl.float32) + gate[None, :, None] * ya3.to(ttgl.float32)
            ).to(dt)
        xfa = xa3.to(ttgl.float32)
        ss = ttgl.sum(ttgl.sum(xfa * xfa, axis=2), axis=0)
        xta = (xfa * (1.0 + nwa3)).to(dt)
        if NKB > 0:
            xb3 = x_b.load(layout=BLK3)
            if PENDING:
                yb3 = y_b.load(layout=BLK3)
                xb3 = (
                    xb3.to(ttgl.float32) + gate[None, :, None] * yb3.to(ttgl.float32)
                ).to(dt)
            xfb = xb3.to(ttgl.float32)
            ss += ttgl.sum(ttgl.sum(xfb * xfb, axis=2), axis=0)
            xtb = (xfb * (1.0 + nwb3)).to(dt)
        if PENDING:
            # N block i < NUM_K stores chunk i of the combined residual.
            S2: ttgl.constexpr = ttgl.SliceLayout(0, BLK3)
            rm2 = m0 + ttgl.arange(0, MR, layout=ttgl.SliceLayout(1, S2))
            kk2 = ttgl.arange(0, BK, layout=ttgl.SliceLayout(0, S2))
            hptr = (
                hout_ptr
                + rm2[:, None].to(ttgl.int64) * stride_hout
                + (k_base + nb * BK + kk2)[None, :]
            )
            if nb < NKA:
                sel_a = ttgl.arange(0, NKA, layout=C3) == nb
                xs = ttgl.sum(ttgl.where(sel_a[:, None, None], xfa, 0.0), axis=0)
                ttgl.store(hptr, xs.to(dt), mask=(rm2 < num_rows)[:, None])
            if NKB > 0:
                if (nb >= NKA) & (nb < NUM_K):
                    sel_b = (NKA + ttgl.arange(0, NKB, layout=C3)) == nb
                    xs = ttgl.sum(ttgl.where(sel_b[:, None, None], xfb, 0.0), axis=0)
                    ttgl.store(hptr, xs.to(dt), mask=(rm2 < num_rows)[:, None])
        x_a.store(xta)
        if NKB > 0:
            x_b.store(xtb)
    else:
        ss = ttgl.zeros([MR], ttgl.float32, ROWS)
        if MR < BLOCK_M:
            # Few rows: the normalized A operands of every chunk go to one zero-padded LDS tile
            # first, then all the WMMAs run (two barriers per program instead of two per chunk).
            a_all = ttgl.allocate_shared_memory(dt, [NUM_K, BLOCK_M, BK], A_SMEM)
            for i in ttgl.static_range(NUM_K):
                a_all.index(i).store(ttgl.zeros([BLOCK_M, BK], dt, BLK))
        nw_2a = nw_a.reshape([NKA, BK])
        if PENDING:
            y_2a = y_a.reshape([NKA * MR, BK])
        if NKB > 0:
            nw_2b = nw_b.reshape([NKB, BK])
            if PENDING:
                y_2b = y_b.reshape([NKB * MR, BK])
        for i in ttgl.static_range(NUM_K):
            if i < NKA:
                x = x_2a.slice(i * MR, MR).load(layout=BLK)
                nw = nw_2a.slice(i, 1).load(layout=BLK).to(ttgl.float32)
                if PENDING:
                    yv = y_2a.slice(i * MR, MR).load(layout=BLK)
            else:
                x = x_2b.slice((i - NKA) * MR, MR).load(layout=BLK)
                nw = nw_2b.slice(i - NKA, 1).load(layout=BLK).to(ttgl.float32)
                if PENDING:
                    yv = y_2b.slice((i - NKA) * MR, MR).load(layout=BLK)
            if PENDING:
                x = (x.to(ttgl.float32) + gate[:, None] * yv.to(ttgl.float32)).to(dt)
                # Each chunk of the combined residual is written by a different N block.
                if nb == i:
                    offs_k = k_base + i * BK + ttgl.arange(0, BK, layout=COLS)
                    ttgl.store(
                        hout_ptr
                        + offs_m[:, None].to(ttgl.int64) * stride_hout
                        + offs_k[None, :],
                        x,
                        mask=mask_m[:, None],
                    )
            xf = x.to(ttgl.float32)
            ss += ttgl.sum(xf * xf, axis=1)
            xt = (xf * (1.0 + nw)).to(dt)
            if MR < BLOCK_M:
                a_all.index(i).slice(0, MR).store(xt)
            elif i < NKA:
                # A full tile: each thread overwrites the x elements it read, so the operand
                # needs no extra LDS and all chunks are staged before the WMMAs.
                x_2a.slice(i * MR, MR).store(xt)
            else:
                x_2b.slice((i - NKA) * MR, MR).store(xt)
    cdna5.tdm.async_wait(0)
    for i in ttgl.static_range(NUM_K):
        if MR < BLOCK_M:
            a = a_all.index(i).load(layout=OPA)
        elif i < NKA:
            a = x_2a.slice(i * MR, MR).load(layout=OPA)
        else:
            a = x_2b.slice((i - NKA) * MR, MR).load(layout=OPA)
        if i < NKA:
            b = w_2a.slice(i * BLOCK_N, BLOCK_N).permute([1, 0]).load(layout=OPB)
        else:
            b = (
                w_2b.slice((i - NKA) * BLOCK_N, BLOCK_N)
                .permute([1, 0])
                .load(layout=OPB)
            )
        acc = cdna5.wmma(a, b, acc)

    ACC_ROWS: ttgl.constexpr = ttgl.SliceLayout(1, ACC)
    ACC_COLS: ttgl.constexpr = ttgl.SliceLayout(0, ACC)
    om = m0 + ttgl.arange(0, BLOCK_M, layout=ACC_ROWS)
    on = nb * BLOCK_N + ttgl.arange(0, BLOCK_N, layout=ACC_COLS)
    ttgl.store(
        part_ptr + (s * part_rows + om[:, None].to(ttgl.int64)) * NP + on[None, :],
        acc,
        mask=(om < num_rows)[:, None],
    )
    if nb == 0:
        ttgl.store(ss_ptr + s * part_rows + offs_m, ss, mask=mask_m)


@gluon.jit
def _hcg_up_kernel(
    part_ptr,
    ss_ptr,
    t_ptr,
    rstd_ptr,
    w_up_ptr,
    x_ptr,
    norm_w_ptr,
    out_ptr,
    g_ptr,
    num_rows,
    part_rows,
    stride_x,
    stride_out,
    inv_hc,
    eps,
    HS: ttgl.constexpr,
    HC: ttgl.constexpr,
    R: ttgl.constexpr,
    NI: ttgl.constexpr,
    S: ttgl.constexpr,
    SPB: ttgl.constexpr,
    SPB_P2: ttgl.constexpr,
    NP: ttgl.constexpr,
    G_COL: ttgl.constexpr,
    REDUCE: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    MR: ttgl.constexpr,
    BLOCK_J: ttgl.constexpr,
    RC: ttgl.constexpr,
    NR_P2: ttgl.constexpr,
    W_SMEM: ttgl.constexpr,
    T_SMEM: ttgl.constexpr,
    T_SMEM_2D: ttgl.constexpr,
    P_SMEM: ttgl.constexpr,
    X_SMEM: ttgl.constexpr,
    G_SMEM: ttgl.constexpr,
    BLK_P: ttgl.constexpr,
    BLK_E: ttgl.constexpr,
    BLK_S: ttgl.constexpr,
    ACC: ttgl.constexpr,
    P_RA: ttgl.constexpr,
):
    """out[m, j] = mean_c sigmoid(t[m] . w_up[c * HS + j]) * normed[m, c * HS + j]; with
    REDUCE, t (= SiLU(sum_s rstd * part_s / HC)), the rstd and the inject logits come from the
    down kernel's split partials, reduced over the first MR rows only (the rows that exist;
    the WMMA tile is padded to BLOCK_M with zeros)."""
    NR: ttgl.constexpr = R // RC
    HJ: ttgl.constexpr = HC * BLOCK_J
    dt: ttgl.constexpr = w_up_ptr.dtype.element_ty
    pid = ttgl.program_id(0)
    mb = ttgl.program_id(1)
    j0 = pid * BLOCK_J
    m0 = mb * BLOCK_M

    w_buf = ttgl.allocate_shared_memory(dt, [NR_P2, HC, BLOCK_J, RC], W_SMEM)
    x_buf = ttgl.allocate_shared_memory(dt, [BLOCK_M, HC, BLOCK_J], X_SMEM)
    w_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_up_ptr + j0 * R,
        shape=(NR, HC, BLOCK_J, RC),
        strides=(RC, HS * R, R, 1),
        block_shape=(NR_P2, HC, BLOCK_J, RC),
        layout=W_SMEM,
    )
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=x_ptr + j0,
        shape=(num_rows, HC, BLOCK_J),
        strides=(stride_x, HS, 1),
        block_shape=(BLOCK_M, HC, BLOCK_J),
        layout=X_SMEM,
    )
    # The weights go last, so that the reduction (or the residual's norm) runs while they
    # stream in.
    if REDUCE:
        # The partials in two copies, [.., P_RA] + [.., R - P_RA] columns.
        p_a = ttgl.allocate_shared_memory(ttgl.float32, [S, MR, P_RA], P_SMEM)
        p_b = ttgl.allocate_shared_memory(ttgl.float32, [S, MR, R - P_RA], P_SMEM)
        p_desc_a = cdna5.tdm.make_tensor_descriptor(
            base=part_ptr,
            shape=(S, num_rows, NP),
            strides=(part_rows * NP, NP, 1),
            block_shape=(S, MR, P_RA),
            layout=P_SMEM,
        )
        p_desc_b = cdna5.tdm.make_tensor_descriptor(
            base=part_ptr + P_RA,
            shape=(S, num_rows, NP - P_RA),
            strides=(part_rows * NP, NP, 1),
            block_shape=(S, MR, R - P_RA),
            layout=P_SMEM,
        )
        cdna5.tdm.async_load(p_desc_a, [0, m0, 0], p_a)
        cdna5.tdm.async_load(p_desc_b, [0, m0, 0], p_b)
    else:
        t_buf = ttgl.allocate_shared_memory(dt, [NR_P2, BLOCK_M, RC], T_SMEM)
        t_desc = cdna5.tdm.make_tensor_descriptor(
            base=t_ptr,
            shape=(NR, num_rows, RC),
            strides=(RC, R, 1),
            block_shape=(NR_P2, BLOCK_M, RC),
            layout=T_SMEM,
        )
        cdna5.tdm.async_load(t_desc, [0, m0, 0], t_buf)
    cdna5.tdm.async_load(x_desc, [m0, 0, 0], x_buf)
    cdna5.tdm.async_load(w_desc, [0, 0, 0, 0], w_buf)

    # Small loads go out before the wait as well: per-split sums of squares (or rstd), norm weight.
    E_MC: ttgl.constexpr = ttgl.SliceLayout(2, BLK_E)
    E_CJ: ttgl.constexpr = ttgl.SliceLayout(0, BLK_E)
    nw_c = ttgl.arange(0, HC, layout=ttgl.SliceLayout(1, E_CJ))
    nw_j = ttgl.arange(0, BLOCK_J, layout=ttgl.SliceLayout(0, E_CJ))
    nw = ttgl.load(norm_w_ptr + nw_c[:, None] * HS + j0 + nw_j[None, :])
    if REDUCE:
        # sq3[m, c, sp] = ss[c * SPB + sp, m]
        S_MC: ttgl.constexpr = ttgl.SliceLayout(2, BLK_S)
        sm = m0 + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, S_MC))
        sc = ttgl.arange(0, HC, layout=ttgl.SliceLayout(0, S_MC))
        sp = ttgl.arange(
            0, SPB_P2, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, BLK_S))
        )
        sq3 = ttgl.load(
            ss_ptr
            + (sc[None, :, None] * SPB + sp[None, None, :]) * part_rows
            + sm[:, None, None],
            mask=(sm < num_rows)[:, None, None] & (sp < SPB)[None, None, :],
            other=0.0,
        )
        # The same sums per split, [S, BLOCK_M], for the partial reduction.
        P_SM: ttgl.constexpr = ttgl.SliceLayout(2, BLK_P)
        ps = ttgl.arange(0, S, layout=ttgl.SliceLayout(1, P_SM))
        pm = m0 + ttgl.arange(0, MR, layout=ttgl.SliceLayout(0, P_SM))
        sq = ttgl.load(
            ss_ptr + ps[:, None] * part_rows + pm[None, :],
            mask=(pm < num_rows)[None, :],
            other=0.0,
        )
        if NI > 0:
            # Only program 0 of each row block finishes the inject logits.
            pc = ttgl.arange(
                0, HC, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, BLK_P))
            )
            pg = ttgl.load(
                part_ptr
                + (ps[:, None, None] * part_rows + pm[None, :, None]) * NP
                + G_COL
                + pc[None, None, :],
                mask=((pm < num_rows) & (pid == 0))[None, :, None],
                other=0.0,
            )
    else:
        rm = m0 + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, E_MC))
        rc_ = ttgl.arange(0, HC, layout=ttgl.SliceLayout(0, E_MC))
        rstd_mc = ttgl.load(
            rstd_ptr + rm[:, None] * HC + rc_[None, :],
            mask=(rm < num_rows)[:, None],
            other=0.0,
        )
    # Everything but the weights has arrived.
    cdna5.tdm.async_wait(1)

    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    if REDUCE:
        rstd_s = ttgl.rsqrt(ttgl.sum(sq3, axis=2) / HS + eps)
        rstd_mc = ttgl.convert_layout(rstd_s, E_MC)
        sbranch = ps // SPB
        scale = ttgl.zeros([S, MR], ttgl.float32, P_SM)
        for b in ttgl.static_range(HC):
            in_b = (sbranch == b)[:, None]
            tot = ttgl.sum(ttgl.where(in_b, sq, 0.0), axis=0)
            scale = ttgl.where(in_b, ttgl.rsqrt(tot / HS + eps)[None, :], scale)
    acc = ttgl.zeros([BLOCK_M, HJ], ttgl.float32, ACC)
    w_2d = w_buf.reshape([NR_P2 * HJ, RC])
    if REDUCE:
        # t of every chunk to one LDS tile first (rows past MR stay zero), then the WMMAs.
        t_all = ttgl.allocate_shared_memory(dt, [NR, BLOCK_M, RC], T_SMEM_2D)
        if MR < BLOCK_M:
            for i in ttgl.static_range(NR):
                t_all.index(i).store(
                    ttgl.zeros([BLOCK_M, RC], dt, ttgl.SliceLayout(0, BLK_P))
                )
        for i in ttgl.static_range(NR):
            if i * RC < P_RA:
                p = p_a.slice(i * RC, RC, dim=2).load(layout=BLK_P)
            else:
                p = p_b.slice(i * RC - P_RA, RC, dim=2).load(layout=BLK_P)
            a = ttgl.sum(p * scale[:, :, None], axis=0) * inv_hc
            t_all.index(i).slice(0, MR).store((a * _sigmoid(a)).to(dt))
    else:
        t_2d = t_buf.reshape([NR_P2 * BLOCK_M, RC])
    xx = x_buf.load(layout=BLK_E).to(ttgl.float32)
    xn = (
        (xx * rstd_mc[:, :, None] * (1.0 + nw.to(ttgl.float32))[None, :, :])
        .to(dt)
        .to(ttgl.float32)
    )
    cdna5.tdm.async_wait(0)
    for i in ttgl.static_range(NR):
        if REDUCE:
            ta = t_all.index(i).load(layout=OPA)
        else:
            ta = t_2d.slice(i * BLOCK_M, BLOCK_M).load(layout=OPA)
        wb = w_2d.slice(i * HJ, HJ).permute([1, 0]).load(layout=OPB)
        acc = cdna5.wmma(ta, wb, acc)

    # Gate in the [row, branch, column] domain of the residual tile.
    g_buf = ttgl.allocate_shared_memory(ttgl.float32, [BLOCK_M, HJ], G_SMEM)
    g_buf.store(_sigmoid(acc))
    gate = g_buf.reshape([BLOCK_M, HC, BLOCK_J]).load(layout=BLK_E)
    out = ttgl.sum(gate * xn, axis=1) * inv_hc
    E_MJ: ttgl.constexpr = ttgl.SliceLayout(1, BLK_E)
    om = m0 + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, E_MJ))
    oj = j0 + ttgl.arange(0, BLOCK_J, layout=ttgl.SliceLayout(0, E_MJ))
    ttgl.store(
        out_ptr + om[:, None].to(ttgl.int64) * stride_out + oj[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=(om < num_rows)[:, None],
    )
    if REDUCE:
        if NI > 0:
            g = ttgl.sum(pg * scale[:, :, None], axis=0)
            G_MC: ttgl.constexpr = ttgl.SliceLayout(0, BLK_P)
            gm = m0 + ttgl.arange(0, MR, layout=ttgl.SliceLayout(1, G_MC))
            gc = ttgl.arange(0, HC, layout=ttgl.SliceLayout(0, G_MC))
            ttgl.store(
                g_ptr + gm[:, None] * HC + gc[None, :],
                g,
                mask=((gm < num_rows) & (pid == 0))[:, None],
            )


def up_layouts(
    block_m: int,
    block_j: int,
    hc: int,
    rc: int,
    s: int,
    spb_p2: int,
    nr_p2: int,
    num_warps: int,
    mr: int = 16,
):
    t_smem_2d = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    w_smem = ttgl.PaddedSharedLayout.with_identity_for(
        [[rc, 8]], [nr_p2, hc, block_j, rc], [3, 2, 1, 0]
    )
    t_smem = ttgl.PaddedSharedLayout.with_identity_for(
        [[rc, 8]], [nr_p2, block_m, rc], [2, 1, 0]
    )
    p_smem = ttgl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    x_smem = ttgl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    g_smem = ttgl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    if mr <= 2:
        # One or two rows: lanes along the columns, warps along columns or rows (no copies
        # of the tile across warps).
        blk_p = ttgl.BlockedLayout(
            [s, 1, 1], [1, 1, 32], [1, mr, num_warps // mr], [2, 1, 0]
        )
    else:
        # Partials [S, rows, RC]: all splits of an element in one thread, so the split sum is local.
        blk_p = ttgl.BlockedLayout([s, 1, 4], [1, 2, 16], [1, num_warps, 1], [2, 1, 0])
    blk_e = ttgl.BlockedLayout([1, 1, 4], [4, 2, 4], [num_warps, 1, 1], [2, 1, 0])
    blk_s = ttgl.BlockedLayout([1, 1, spb_p2], [8, 4, 1], [num_warps, 1, 1], [2, 1, 0])
    # [BLOCK_M, HC * BLOCK_J] output: warps along N.
    warp_bases = [[0, 1 << i] for i in range(num_warps.bit_length() - 1)]
    acc = ttgl.amd.AMDWMMALayout(3, True, warp_bases, [], [16, 16, 32])
    return w_smem, t_smem, t_smem_2d, p_smem, x_smem, g_smem, blk_p, blk_e, blk_s, acc


def launch_up(
    grid,
    part,
    ss,
    t,
    rstd,
    w_up,
    x,
    norm_weight,
    out,
    g,
    m,
    inv_hc,
    eps,
    *,
    hs,
    hc,
    r,
    ni,
    s,
    spb,
    np_,
    g_col,
    reduce,
    block_m,
    block_j,
    rc,
    num_warps,
):
    nr_p2 = triton.next_power_of_2(r // rc)
    spb_p2 = triton.next_power_of_2(spb)
    mr = min(block_m, triton.next_power_of_2(m)) if reduce else block_m
    layouts = up_layouts(block_m, block_j, hc, rc, s, spb_p2, nr_p2, num_warps, mr)
    w_smem, t_smem, t_smem_2d, p_smem, x_smem, g_smem, blk_p, blk_e, blk_s, acc = (
        layouts
    )
    _hcg_up_kernel[grid](
        part,
        ss,
        t,
        rstd,
        w_up,
        x,
        norm_weight,
        out,
        g,
        m,
        m,
        x.stride(0),
        out.stride(0),
        inv_hc,
        eps,
        HS=hs,
        HC=hc,
        R=r,
        NI=ni,
        S=s,
        SPB=spb,
        SPB_P2=spb_p2,
        NP=np_,
        G_COL=g_col,
        REDUCE=reduce,
        BLOCK_M=block_m,
        MR=mr,
        BLOCK_J=block_j,
        RC=rc,
        NR_P2=nr_p2,
        W_SMEM=w_smem,
        T_SMEM=t_smem,
        T_SMEM_2D=t_smem_2d,
        P_SMEM=p_smem,
        X_SMEM=x_smem,
        G_SMEM=g_smem,
        BLK_P=blk_p,
        BLK_E=blk_e,
        BLK_S=blk_s,
        ACC=acc,
        P_RA=1 << (r.bit_length() - 1),
        num_warps=num_warps,
    )


def down_layouts(
    block_m: int, block_n: int, bk: int, num_warps: int, num_k: int, mr: int = 16
):
    """(X_SMEM, W_SMEM, X_SMEM_B, W_SMEM_B, V_SMEM, A_SMEM, BLK, ACC) for ``_hcg_down_kernel``."""
    nk_p2 = triton.next_power_of_2(num_k)
    nka = nk_p2 if nk_p2 == num_k else nk_p2 // 2
    nkb = max(num_k - nka, 1)
    x_smem = ttgl.PaddedSharedLayout.with_identity_for(
        [[bk, 8]], [nka, mr, bk], [2, 1, 0]
    )
    w_smem = ttgl.PaddedSharedLayout.with_identity_for(
        [[bk, 8]], [nka, block_n, bk], [2, 1, 0]
    )
    x_smem_b = ttgl.PaddedSharedLayout.with_identity_for(
        [[bk, 8]], [nkb, mr, bk], [2, 1, 0]
    )
    w_smem_b = ttgl.PaddedSharedLayout.with_identity_for(
        [[bk, 8]], [nkb, block_n, bk], [2, 1, 0]
    )
    v_smem = ttgl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    a_smem = ttgl.PaddedSharedLayout.with_identity_for(
        [[bk, 8]], [block_m, bk], [1, 0]
    )  # per chunk
    blk = ttgl.BlockedLayout([1, 8], [1, 32], [num_warps, 1], [1, 0])
    # The 16 x 16 tiles of the output over the warps, columns first; warps left over repeat them.
    log2_warps = num_warps.bit_length() - 1
    warp_bases = [[0, 1 << i] for i in range((block_n // 16).bit_length() - 1)]
    warp_bases += [[1 << i, 0] for i in range((block_m // 16).bit_length() - 1)]
    warp_bases = (warp_bases + [[0, 0]] * log2_warps)[:log2_warps]
    acc = ttgl.amd.AMDWMMALayout(3, True, warp_bases, [], [16, 16, 32])
    return x_smem, w_smem, x_smem_b, w_smem_b, v_smem, a_smem, blk, acc


def launch_down(
    grid,
    h,
    y,
    gp,
    x,
    w_down,
    w_inject,
    norm_weight,
    part,
    ss,
    m,
    inv_hc,
    *,
    k,
    hs,
    hc,
    r,
    ni,
    nb_down,
    np_,
    spb,
    pending,
    block_m,
    block_n,
    bk,
    num_warps,
):
    num_k = hs // spb // bk
    nk = triton.next_power_of_2(num_k)
    mr = min(block_m, triton.next_power_of_2(m))
    x_smem, w_smem, x_smem_b, w_smem_b, v_smem, a_smem, blk, acc = down_layouts(
        block_m, block_n, bk, num_warps, num_k, mr
    )
    _hcg_down_kernel[grid](
        h,
        y,
        gp,
        x,
        w_down,
        w_inject,
        norm_weight,
        part,
        ss,
        m,
        m,
        h.stride(0),
        y.stride(0),
        x.stride(0),
        inv_hc,
        K=k,
        HS=hs,
        HC=hc,
        R=r,
        NI=ni,
        NI_ROWS=max(ni, 1),
        NB_DOWN=nb_down,
        NP=np_,
        SPB=spb,
        PENDING=pending,
        BLOCK_M=block_m,
        MR=mr,
        BLOCK_N=block_n,
        BK=bk,
        NUM_K_P2=nk,
        X_SMEM=x_smem,
        W_SMEM=w_smem,
        X_SMEM_B=x_smem_b,
        W_SMEM_B=w_smem_b,
        V_SMEM=v_smem,
        A_SMEM=a_smem,
        BLK=blk,
        ACC=acc,
        BATCH=mr == block_m,
        BLK3=ttgl.BlockedLayout([1, 1, 8], [1, 1, 32], [1, num_warps, 1], [2, 1, 0]),
        num_warps=num_warps,
    )


@gluon.jit
def _sigmoid_rcp(x):
    # A reciprocal and a multiply (<= 2.5 fp32 ulp); the gate is multiplied into BF16 data.
    return ttgl.fdiv(1.0, 1.0 + ttgl.exp2(-x * LOG2E), approx=True)


@gluon.jit
def _hcg_up_prefill_kernel(
    act_ptr,
    w_up_ptr,
    x_ptr,
    out_ptr,
    inj_ptr,
    parts_ptr,
    num_rows,
    n_groups,
    stride_act,
    stride_x,
    stride_out,
    inv_hc,
    HS: ttgl.constexpr,
    HC: ttgl.constexpr,
    R: ttgl.constexpr,
    RC: ttgl.constexpr,
    NRA: ttgl.constexpr,
    NRB: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_J: ttgl.constexpr,
    INJECT: ttgl.constexpr,
    W_SMEM: ttgl.constexpr,
    W_SMEM_B: ttgl.constexpr,
    T_SMEM: ttgl.constexpr,
    X_SMEM: ttgl.constexpr,
    I_SMEM: ttgl.constexpr,
    ACC: ttgl.constexpr,
    ACC_P: ttgl.constexpr,
    BLK_I: ttgl.constexpr,
):
    """``hc_triton._hc_mix_up_branches_kernel`` as a persistent kernel: program (cb, g) copies
    w_up[c * HS + j0 : + BLOCK_J] of every branch into LDS once and walks row blocks g, g + G,
    ... (the Triton kernel reads that slice again for every row block). t has two LDS buffers
    (block i + 2 streams in from the end of block i's matrix products), x one (block i + 1
    streams in from the end of block i's epilogue)."""
    ttgl.static_assert(
        HC == 4, "one accumulator per branch, written out for 4 branches"
    )
    dt: ttgl.constexpr = w_up_ptr.dtype.element_ty
    NR: ttgl.constexpr = NRA + NRB
    HJ: ttgl.constexpr = HC * BLOCK_J
    cb = ttgl.program_id(0)
    g = ttgl.program_id(1)
    j0 = cb * BLOCK_J
    n_mb = (num_rows + BLOCK_M - 1) // BLOCK_M
    n_my = (n_mb - g + n_groups - 1) // n_groups

    w_a = ttgl.allocate_shared_memory(dt, [NRA, HC, BLOCK_J, RC], W_SMEM)
    t_buf = ttgl.allocate_shared_memory(dt, [2 * NR, BLOCK_M, RC], T_SMEM)
    x_buf = ttgl.allocate_shared_memory(dt, [HC, BLOCK_M, BLOCK_J], X_SMEM)
    wa_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_up_ptr + j0 * R,
        shape=(NRA, HC, BLOCK_J, RC),
        strides=(RC, HS * R, R, 1),
        block_shape=(NRA, HC, BLOCK_J, RC),
        layout=W_SMEM,
    )
    # Rows past num_rows read as zero.
    t_desc = cdna5.tdm.make_tensor_descriptor(
        base=act_ptr,
        shape=(num_rows, R),
        strides=(stride_act, 1),
        block_shape=(BLOCK_M, RC),
        layout=T_SMEM,
    )
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=x_ptr + j0,
        shape=(HC, num_rows, BLOCK_J),
        strides=(HS, stride_x, 1),
        block_shape=(HC, BLOCK_M, BLOCK_J),
        layout=X_SMEM,
    )
    # Issue order: w, t(g), x(g), t(g + G). Copies of a wave complete in order, and issuing
    # waits while 10 are outstanding, so no wait below may leave more than that in flight.
    cdna5.tdm.async_load(wa_desc, [0, 0, 0, 0], w_a)
    if NRB > 0:
        w_b = ttgl.allocate_shared_memory(dt, [NRB, HC, BLOCK_J, RC], W_SMEM_B)
        wb_desc = cdna5.tdm.make_tensor_descriptor(
            base=w_up_ptr + j0 * R + NRA * RC,
            shape=(NRB, HC, BLOCK_J, RC),
            strides=(RC, HS * R, R, 1),
            block_shape=(NRB, HC, BLOCK_J, RC),
            layout=W_SMEM_B,
        )
        cdna5.tdm.async_load(wb_desc, [0, 0, 0, 0], w_b)
    for k in ttgl.static_range(NR):
        cdna5.tdm.async_load(t_desc, [g * BLOCK_M, k * RC], t_buf.index(k))
    cdna5.tdm.async_load(x_desc, [0, g * BLOCK_M, 0], x_buf)
    m1 = ttgl.minimum(g + n_groups, n_mb - 1)
    for k in ttgl.static_range(NR):
        cdna5.tdm.async_load(t_desc, [m1 * BLOCK_M, k * RC], t_buf.index(NR + k))

    w_a2 = w_a.reshape([NRA * HJ, RC])
    x2 = x_buf.reshape([HC * BLOCK_M, BLOCK_J])
    if NRB > 0:
        w_b2 = w_b.reshape([NRB * HJ, RC])
    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    if INJECT:
        OPA_P: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC_P, 8)
        OPB_P: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC_P, 8)
        # inj_buf[c, o, jj] = inj[o, c * HS + j0 + jj], zero for o >= HC (tiles are 16 wide).
        inj_buf = ttgl.allocate_shared_memory(dt, [HC, 16, BLOCK_J], I_SMEM)
        ic = ttgl.arange(0, HC, layout=ttgl.SliceLayout(1, ttgl.SliceLayout(2, BLK_I)))
        io = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(2, BLK_I)))
        ij = ttgl.arange(
            0, BLOCK_J, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, BLK_I))
        )
        wi = ttgl.load(
            inj_ptr
            + io[None, :, None] * (HC * HS)
            + ic[:, None, None] * HS
            + j0
            + ij[None, None, :],
            mask=(io < HC)[None, :, None],
            other=0.0,
        )
        inj_buf.store(wi)
        inj2 = inj_buf.reshape([HC * 16, BLOCK_J])
        ttgl.barrier()

    for i in range(n_my):
        mb = g + i * n_groups
        tb = (i % 2) * NR
        # Copies past this program's last block load the grid's last block instead, so every
        # iteration issues the same copies and the wait counts below hold.
        nxt = ttgl.minimum(mb + 2 * n_groups, n_mb - 1)
        nx1 = ttgl.minimum(mb + n_groups, n_mb - 1)
        # t(i) has arrived (and w on the first pass); x(i) and t(i + 1) may be in flight.
        cdna5.tdm.async_wait(1 + NR)
        acc0 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
        acc1 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
        acc2 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
        acc3 = ttgl.zeros([BLOCK_M, BLOCK_J], ttgl.float32, ACC)
        for k in ttgl.static_range(NR):
            # w chunk k as [HC * BLOCK_J, RC] rows, branch c at rows c * BLOCK_J.
            a = t_buf.index(tb + k).load(layout=OPA)
            if k < NRA:
                wk = w_a2.slice(k * HJ, HJ)
            else:
                wk = w_b2.slice((k - NRA) * HJ, HJ)
            acc0 = cdna5.wmma(
                a, wk.slice(0, BLOCK_J).permute([1, 0]).load(layout=OPB), acc0
            )
            acc1 = cdna5.wmma(
                a, wk.slice(BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB), acc1
            )
            acc2 = cdna5.wmma(
                a, wk.slice(2 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB), acc2
            )
            acc3 = cdna5.wmma(
                a, wk.slice(3 * BLOCK_J, BLOCK_J).permute([1, 0]).load(layout=OPB), acc3
            )
        # Every warp is done with this t buffer before t(i + 2) overwrites it.
        ttgl.barrier()
        for k in ttgl.static_range(NR):
            cdna5.tdm.async_load(t_desc, [nxt * BLOCK_M, k * RC], t_buf.index(tb + k))
        # x(i) has arrived; the t copies issued after it may be in flight.
        cdna5.tdm.async_wait(NR)
        out = _sigmoid_rcp(acc0) * x2.slice(0, BLOCK_M).load(layout=ACC).to(
            ttgl.float32
        )
        out += _sigmoid_rcp(acc1) * x2.slice(BLOCK_M, BLOCK_M).load(layout=ACC).to(
            ttgl.float32
        )
        out += _sigmoid_rcp(acc2) * x2.slice(2 * BLOCK_M, BLOCK_M).load(layout=ACC).to(
            ttgl.float32
        )
        out += _sigmoid_rcp(acc3) * x2.slice(3 * BLOCK_M, BLOCK_M).load(layout=ACC).to(
            ttgl.float32
        )
        om = mb * BLOCK_M + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, ACC))
        oj = j0 + ttgl.arange(0, BLOCK_J, layout=ttgl.SliceLayout(0, ACC))
        ttgl.store(
            out_ptr + om[:, None].to(ttgl.int64) * stride_out + oj[None, :],
            (out * inv_hc).to(out_ptr.dtype.element_ty),
            mask=(om < num_rows)[:, None],
        )
        if INJECT:
            p = ttgl.zeros([BLOCK_M, 16], ttgl.float32, ACC_P)
            for c in ttgl.static_range(HC):
                p = cdna5.wmma(
                    x2.slice(c * BLOCK_M, BLOCK_M).load(layout=OPA_P),
                    inj2.slice(c * 16, 16).permute([1, 0]).load(layout=OPB_P),
                    p,
                )
            pm = mb * BLOCK_M + ttgl.arange(
                0, BLOCK_M, layout=ttgl.SliceLayout(1, ACC_P)
            )
            po = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, ACC_P))
            ttgl.store(
                parts_ptr
                + (cb * num_rows + pm[:, None]).to(ttgl.int64) * HC
                + po[None, :],
                p,
                mask=(pm < num_rows)[:, None] & (po < HC)[None, :],
            )
        # Every warp is done with x before x(i + 1) overwrites it.
        ttgl.barrier()
        cdna5.tdm.async_load(x_desc, [0, nx1 * BLOCK_M, 0], x_buf)
    cdna5.tdm.async_wait(0)


# At this rank the kernel's buffers take 315 of a WGP's 320 KB of LDS.
_UP_PREFILL_MAX_RANK = 320


def up_prefill_supported(x: torch.Tensor, w_up: torch.Tensor, hc: int) -> bool:
    """What ``launch_up_prefill`` needs beyond ``hc_mix_prefill_gfx1250_supported``: four
    branches, a rank that fits the LDS, and 16-byte bases and rows for the TDM copies."""
    return (
        hc == 4
        and w_up.shape[1] <= _UP_PREFILL_MAX_RANK
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w_up.data_ptr() % 16 == 0
    )


def _padded(*shape):
    order = list(reversed(range(len(shape))))
    return ttgl.PaddedSharedLayout.with_identity_for(
        [[shape[-1], 8]], list(shape), order
    )


def launch_up_prefill(act, w_up, x, out, hc: int, hs: int, inject=None, parts=None):
    """out = mean_c sigmoid(act @ w_up[c].T) * x[:, c] and, given ``inject``, the combine's
    inject dots per 64 columns into ``parts``, as ``hc_triton._hc_mix_up_branches_kernel``."""
    rows, r = act.shape
    blk = rc = 64
    num_warps = 4
    nr = r // rc
    nra = 1 << (nr.bit_length() - 1)
    nrb = nr - nra
    col_blocks = hs // blk
    wgps = torch.cuda.get_device_properties(x.device).multi_processor_count
    groups = max(1, min(triton.cdiv(rows, blk), wgps // col_blocks))
    _hcg_up_prefill_kernel[(col_blocks, groups)](
        act,
        w_up,
        x,
        out,
        x if inject is None else inject,
        out if parts is None else parts,
        rows,
        groups,
        act.stride(0),
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HS=hs,
        HC=hc,
        R=r,
        RC=rc,
        NRA=nra,
        NRB=nrb,
        BLOCK_M=blk,
        BLOCK_J=blk,
        INJECT=inject is not None,
        W_SMEM=_padded(nra, hc, blk, rc),
        W_SMEM_B=_padded(max(nrb, 1), hc, blk, rc),
        T_SMEM=_padded(blk, rc),
        X_SMEM=_padded(hc, blk, blk),
        I_SMEM=_padded(hc, 16, blk),
        # The warps split the 4 x 4 output tiles 2 x 2, and the 4 x 1 inject tiles by rows.
        ACC=ttgl.amd.AMDWMMALayout(3, True, [[0, 1], [1, 0]], [], [16, 16, 32]),
        ACC_P=ttgl.amd.AMDWMMALayout(3, True, [[1, 0], [2, 0]], [], [16, 16, 32]),
        BLK_I=ttgl.BlockedLayout([1, 1, 8], [1, 4, 8], [1, num_warps, 1], [2, 1, 0]),
        num_warps=num_warps,
    )
