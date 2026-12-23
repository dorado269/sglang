"""Request-relative QSA prefill scores in Gluon for gfx1250.

Same scores, bit for bit, as the kernel of ``qsa_mqa.py``, which launches this one for
batches with enough scores. Prefill scoring is bound by its stores, so a program serves
the rows of one request at a time, whose scores land in consecutive columns, and moves
each tile through LDS once to store whole cache lines. One wave keeps the queries of 16
rows in registers and walks over a range of keys, which the Tensor Data Mover copies into
LDS a tile ahead.
"""

from __future__ import annotations

import functools

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna5

_NO_ROW = gl.constexpr(0x7FFFFFFF)
_BLOCK_M = 16
_BLOCK_N = 64
# Keys a program walks over: the longest range that still gives the GPU enough programs.
_SPANS = (1024, 512)
_MIN_PROGRAMS = 2048
# With fewer scores than this the start of the programs costs more than the stores.
_MIN_SCORES = 1 << 24


@gluon.jit
def _head_scores(
    q, k, head: gl.constexpr, BLOCK_M: gl.constexpr, HEAD_DIM: gl.constexpr
):
    zero = gl.zeros([BLOCK_M, k.shape[1]], gl.float32, layout=k.type.layout.parent)
    q = gl.amd.slice(q, [BLOCK_M, HEAD_DIM], [head * BLOCK_M, 0])
    return gl.maximum(cdna5.wmma(q, k, zero), 0.0)


@gluon.jit
def _qsa_prefill_scores_kernel(
    q,
    k,
    logits,
    row_starts,
    row_ends,
    rows,
    keys,
    stride_logits,
    score_scale,
    HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPAN: gl.constexpr,
    SMEM: gl.constexpr,
    MMA: gl.constexpr,
    STORE: gl.constexpr,
    num_warps: gl.constexpr,
):
    Q_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    K_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    first_row = gl.program_id(0) * BLOCK_M
    first_col = gl.program_id(1) * SPAN

    row = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, STORE))
    in_range = row < rows
    starts = gl.load(row_starts + row, mask=in_range, other=0)
    ends = gl.minimum(gl.load(row_ends + row, mask=in_range, other=0), keys)
    lengths = ends - starts
    # Rows without a score in this program's columns take no part.
    starts = gl.where(lengths > first_col, starts, _NO_ROW)
    start = gl.min(starts, axis=0)
    if start == _NO_ROW:
        return

    # Queries [HEADS x BLOCK_M, HEAD_DIM]: a lane holds the same row of every head.
    q_row = gl.arange(0, HEADS * BLOCK_M, layout=gl.SliceLayout(1, Q_OP))
    q_dim = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, Q_OP))
    q_pos = (first_row + q_row % BLOCK_M).to(gl.int64) * HEADS + q_row // BLOCK_M
    queries = gl.load(
        q + q_pos[:, None] * HEAD_DIM + q_dim[None, :],
        mask=(first_row + q_row % BLOCK_M < rows)[:, None],
        other=0.0,
    ).to(gl.bfloat16)

    # The mover zero-fills keys at or past ``keys`` without reading memory.
    buffers = gl.allocate_shared_memory(
        k.dtype.element_ty, [2, BLOCK_N, HEAD_DIM], SMEM
    )
    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k,
        shape=(keys, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        block_shape=(BLOCK_N, HEAD_DIM),
        layout=SMEM,
    )
    col = first_col + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, STORE))
    out = logits + row[:, None].to(gl.int64) * stride_logits + col[None, :]
    inverse = 1.0 / score_scale
    # One pass a request; a block of rows only holds several where requests meet.
    while start != _NO_ROW:
        mine = starts == start
        longest = gl.max(gl.where(mine, lengths, 0), axis=0)
        cdna5.tdm.async_load(k_desc, [start + first_col, 0], buffers.index(0))
        for tile in range(gl.cdiv(gl.minimum(longest - first_col, SPAN), BLOCK_N)):
            next_key = start + first_col + (tile + 1) * BLOCK_N
            cdna5.tdm.async_load(k_desc, [next_key, 0], buffers.index((tile + 1) % 2))
            cdna5.tdm.async_wait(1)
            tile_keys = (
                buffers.index(tile % 2)
                .permute((1, 0))
                .load(layout=K_OP)
                .to(gl.bfloat16)
            )
            scores = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, layout=MMA)
            # The order in which the generic kernel's reduction adds the heads.
            for head in gl.static_range(HEADS // 2):
                scores = scores + (
                    _head_scores(queries, tile_keys, head, BLOCK_M, HEAD_DIM)
                    + _head_scores(
                        queries, tile_keys, head + HEADS // 2, BLOCK_M, HEAD_DIM
                    )
                )
            # scores / score_scale, correctly rounded without the full division.
            quotient = scores * inverse
            remainder = gl.fma(-quotient, score_scale, scores)
            quotient = gl.fma(remainder, inverse, quotient)
            gl.store(
                out + tile * BLOCK_N,
                gl.convert_layout(quotient, STORE),
                mask=mine[:, None],
            )
        cdna5.tdm.async_wait(0)
        start = gl.min(gl.where(starts > start, starts, _NO_ROW), axis=0)


@functools.lru_cache(maxsize=None)
def _layouts(head_dim: int):
    repeats = [[0, 1 << i] for i in range((_BLOCK_N // 16).bit_length() - 1)]
    return dict(
        # 16 elements of padding a key keep the lanes of one LDS read in different banks.
        SMEM=gl.PaddedSharedLayout.with_identity_for(
            [[head_dim, 16]], [_BLOCK_N, head_dim], [1, 0]
        ),
        MMA=gl.amd.AMDWMMALayout(3, True, [], repeats, [_BLOCK_M, 16, 32]),
        # Four rows x one 128-byte line a store.
        STORE=gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0]),
    )


def can_launch_qsa_prefill_scores(q: torch.Tensor, k: torch.Tensor, width: int) -> bool:
    """Four heads of 128 (bf16 or fp8 e4m3, q and k alike) and enough scores to fill the
    GPU. The caller checks the GPU."""
    return (
        q.dtype == k.dtype
        and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and tuple(q.shape[1:]) == (4, 128)
        and q.shape[0] * width >= _MIN_SCORES
        and k.shape[0] > 0
    )


def launch_qsa_prefill_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: float,
) -> None:
    """Score into fp32 ``logits`` [rows, width], whose rows are a multiple of
    ``_BLOCK_N`` apart. Columns at or past a row's length may be written too."""
    rows, heads, head_dim = q.shape
    width = logits.shape[1]
    assert logits.stride(0) % _BLOCK_N == 0
    row_blocks = triton.cdiv(rows, _BLOCK_M)
    span = next(
        (s for s in _SPANS if row_blocks * triton.cdiv(width, s) >= _MIN_PROGRAMS),
        _SPANS[-1],
    )
    _qsa_prefill_scores_kernel[(row_blocks, triton.cdiv(width, span))](
        q.contiguous(),
        k[:, 0].contiguous(),
        logits,
        row_starts.to(device=q.device, dtype=torch.int32).contiguous(),
        row_ends.to(device=q.device, dtype=torch.int32).contiguous(),
        rows,
        k.shape[0],
        logits.stride(0),
        float(score_scale),
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        SPAN=span,
        num_warps=1,
        **_layouts(head_dim),
    )
