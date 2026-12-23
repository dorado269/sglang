"""QSA prefill attention-layer kernels on gfx1250 against the kernels they
replace, bit for bit.

Sparse prefill attention over more than 512 query rows runs a TDM-gather Gluon
kernel whose online softmax takes the same 32-token blocks in the same order as
``_sparse_gqa_chunk_prefill`` at (BLOCK_N 32, 2 warps, 3 stages), the gfx1250
tile for those batches. Checked directly on edge cases (early rows with -1
tails, two entries over one slot-table row, -1 holes, pool rows past 2**32
bytes) and through ``sparse_gqa_paged_prefill_triton``, where 129-512 rows and
unsupported layouts keep the Triton kernel.

The q / k Gemma RMSNorm + gate split runs 8 rows per CTA from 9216 q rows
(Gluon), against the one-row-per-CTA Triton kernel: the model's layout, partial
last CTAs, an odd token stride, and below its threshold.
"""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers import qk_norm
from sglang.srt.layers.attention.qsa import sparse_attn
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd")

Q_HEADS, KV_HEADS, HEAD_DIM, TOPK = 24, 2, 256, 2048
SCALE = HEAD_DIM**-0.5
TDM_TILE = (32, 2, 3)


def _gfx1250() -> bool:
    return torch.cuda.is_available() and is_hip() and is_gfx1250_supported()


def _bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _attention_case(entries, *, shared_row=False, holes=False, pool_offset=0, seed=0):
    """entries: [(prefix, rows)], each on a slot-table row of its own, or all on
    one (``shared_row``, as prefill context parallelism splits a request). Entry
    rows see prefix + 1 ... prefix + rows tokens of their row, up to TOPK of them
    in random order, then -1. Unused pool rows hold NaN, so a wrong row shows."""
    torch.manual_seed(seed)
    table_rows = 1 if shared_row else len(entries)
    lengths = [0] * table_rows
    for e, (prefix, rows) in enumerate(entries):
        lengths[e % table_rows] = max(lengths[e % table_rows], prefix + rows)
    used = sum(lengths)
    pool = pool_offset + 2 * used + 64
    k, v = (
        torch.empty(
            (pool, KV_HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda"
        )
        for _ in range(2)
    )
    perm = (torch.randperm(2 * used, device="cuda")[:used] + pool_offset).to(
        torch.int32
    )
    for x in (k, v):
        x.view(torch.uint8).fill_(0x7F)
        x[perm.long()] = (
            torch.randn((used, KV_HEADS, HEAD_DIM), device="cuda").mul(0.5).to(x.dtype)
        )
    table = torch.zeros((table_rows, max(lengths)), dtype=torch.int32, device="cuda")
    for t, start in enumerate([0, *torch.tensor(lengths).cumsum(0).tolist()[:-1]]):
        table[t, : lengths[t]] = perm[start : start + lengths[t]]

    visible = torch.cat([torch.arange(p + 1, p + r + 1) for p, r in entries]).cuda()
    span = int(visible.max())
    keys = torch.rand((visible.shape[0], span), device="cuda")
    keys.masked_fill_(torch.arange(span, device="cuda")[None] >= visible[:, None], 2)
    order = keys.topk(min(TOPK, span), dim=1, largest=False)
    indices = torch.where(order.values < 1, order.indices, -1)
    indices = F.pad(indices, (0, TOPK - indices.shape[1]), value=-1).to(torch.int32)
    if holes:
        indices.masked_fill_(torch.rand(indices.shape, device="cuda") < 0.1, -1)

    rows = torch.tensor([r for _, r in entries])
    entry = torch.repeat_interleave(torch.arange(len(entries)), rows).cuda()
    row_table = table[entry % table_rows]
    slots = torch.where(
        indices >= 0, row_table.gather(1, indices.clamp(min=0).long()), -1
    ).to(torch.int32)
    q = torch.randn((visible.shape[0], Q_HEADS, HEAD_DIM), device="cuda").mul(0.5)
    return dict(
        q=q.to(torch.bfloat16),
        k=k,
        v=v,
        table=table,
        indices=indices,
        slots=slots,
        cu_q=F.pad(rows.cumsum(0), (1, 0)).to(torch.int32).cuda(),
        kv_lens=torch.tensor([p + r for p, r in entries], dtype=torch.int32).cuda(),
        max_q=int(rows.max()),
    )


def _paged(c, **overrides):
    c = {**c, **overrides}
    return sparse_attn.sparse_gqa_paged_prefill_triton(
        c["q"],
        c["k"],
        c["v"],
        c["table"],
        c["indices"],
        c["cu_q"],
        c["kv_lens"],
        SCALE,
        max_q=c["max_q"],
    )


def _triton_at_tdm_tile(c, **overrides):
    with (
        patch.object(sparse_attn, "_use_sparse_prefill_tdm", return_value=False),
        patch.object(sparse_attn, "_get_best_config", return_value=TDM_TILE),
    ):
        return _paged(c, **overrides)


@unittest.skipUnless(
    _gfx1250() and sparse_attn._sparse_prefill_tdm_module() is not None,
    "the TDM sparse prefill kernel runs on gfx1250 with Gluon's cdna5 ops",
)
class TestQSASparsePrefillTDM(CustomTestCase):
    def test_edge_cases(self):
        from sglang.srt.layers.attention.qsa.sparse_prefill_tdm import (
            sparse_prefill_tdm,
            sparse_prefill_tdm_supported,
        )

        cases = {
            "early rows": dict(entries=[(0, 700)]),
            "two entries over one table row": dict(
                entries=[(5000, 500), (5500, 700)], shared_row=True
            ),
            "three requests": dict(entries=[(3000, 300), (0, 200), (9000, 400)]),
            "holes": dict(entries=[(12000, 512)], holes=True),
            "pool rows past 2**32 bytes": dict(
                entries=[(9000, 256)], pool_offset=8_500_000
            ),
        }
        for seed, (name, kwargs) in enumerate(cases.items()):
            with self.subTest(name):
                c = _attention_case(**kwargs, seed=seed)
                out = torch.full_like(c["q"], float("nan"))
                self.assertTrue(
                    sparse_prefill_tdm_supported(
                        c["q"], c["k"], c["v"], out, c["slots"]
                    )
                )
                got = sparse_prefill_tdm(
                    c["q"],
                    c["k"],
                    c["v"],
                    out,
                    c["slots"],
                    c["cu_q"],
                    c["kv_lens"],
                    SCALE,
                    max_q=c["max_q"],
                )
                want = _triton_at_tdm_tile(c)
                self.assertFalse(torch.isnan(got.float()).any().item())
                self.assertTrue(_bits_equal(got, want))
                del c, out, got, want

    def test_dispatch(self):
        from sglang.srt.layers.attention.qsa import sparse_prefill_tdm

        cases = {
            "1200 rows": (dict(entries=[(20000, 1200)]), {}, True),
            "two entries over one table row, int64 cu_q / kv_lens": (
                dict(entries=[(20000, 500), (20500, 700)], shared_row=True),
                {"cu_q": torch.int64, "kv_lens": torch.int64},
                True,
            ),
            "513 rows": (dict(entries=[(3000, 300), (0, 213)]), {}, True),
            "512 rows": (dict(entries=[(3000, 300), (0, 212)]), {}, False),
            "200 rows": (dict(entries=[(3000, 200)]), {}, False),
            "int64 slot table": (
                dict(entries=[(20000, 1200)]),
                {"table": torch.int64},
                False,
            ),
        }
        for seed, (name, (kwargs, casts, takes_tdm)) in enumerate(cases.items()):
            with self.subTest(name):
                c = _attention_case(**kwargs, seed=seed)
                c.update({key: c[key].to(dtype) for key, dtype in casts.items()})
                with patch.object(
                    sparse_prefill_tdm,
                    "sparse_prefill_tdm",
                    wraps=sparse_prefill_tdm.sparse_prefill_tdm,
                ) as spy:
                    got = _paged(c)
                self.assertEqual(spy.call_count, int(takes_tdm))
                self.assertTrue(_bits_equal(got, _triton_at_tdm_tile(c)))


def _qkv(tokens, heads, kv_heads, pad, seed):
    """q_gate and k as the model gets them: column slices of the qkv projection."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    width = (heads * 2 + kv_heads * 2) * HEAD_DIM
    qkv = torch.randn((tokens, width + pad), device="cuda", generator=g).mul(2)
    q_gate, k, _ = qkv.to(torch.bfloat16)[:, :width].split(
        [heads * 2 * HEAD_DIM, kv_heads * HEAD_DIM, kv_heads * HEAD_DIM], dim=-1
    )
    q_weight, k_weight = (
        torch.randn(HEAD_DIM, device="cuda", generator=g).mul(0.1).to(torch.bfloat16)
        for _ in range(2)
    )
    return q_gate, k, q_weight, k_weight


def _qk_norm_gate(case, heads, rows_kernel):
    q_gate, k, q_weight, k_weight = case
    if rows_kernel:
        force = patch.object(qk_norm, "_QK_NORM_GATE_ROWS_MIN_Q_ROWS", 0)
    else:
        force = patch.object(qk_norm, "_use_qk_norm_gate_rows", return_value=False)
    with force:
        return qk_norm.fused_qk_gemma_rmsnorm_with_gate(
            q_gate, k, q_weight, k_weight, 1e-6, HEAD_DIM, heads
        )


@unittest.skipUnless(
    _gfx1250() and qk_norm._qk_norm_gate_rows_launcher() is not None,
    "the many-rows q / k norm kernel runs on gfx1250 with Gluon",
)
class TestQKNormGateRows(CustomTestCase):
    def test_against_one_row_per_cta(self):
        layouts = ((24, 2, 0), (24, 2, 1), (5, 1, 0), (3, 3, 0))
        for seed, ((heads, kv_heads, pad), tokens) in enumerate(
            (layout, tokens)
            for layout in layouts
            for tokens in (1, 7, 37, 257, 2048, 16000)
        ):
            with self.subTest(heads=heads, kv_heads=kv_heads, pad=pad, tokens=tokens):
                case = _qkv(tokens, heads, kv_heads, pad, seed)
                want = _qk_norm_gate(case, heads, rows_kernel=False)
                got = _qk_norm_gate(case, heads, rows_kernel=True)
                for name, a, b in zip(("q", "k", "gate"), want, got):
                    self.assertTrue(_bits_equal(a, b), name)

    def test_dispatch(self):
        threshold = qk_norm._QK_NORM_GATE_ROWS_MIN_Q_ROWS
        for tokens, takes_rows_kernel in (
            (threshold // 24 - 1, False),
            (threshold // 24, True),
            (16000, True),
        ):
            with self.subTest(tokens=tokens):
                case = _qkv(tokens, 24, 2, 0, tokens)
                q_gate, k, q_weight, k_weight = case
                taken = qk_norm._use_qk_norm_gate_rows(
                    q_gate.view(tokens, 24, -1),
                    k.view(tokens, 2, -1),
                    q_weight,
                    k_weight,
                )
                self.assertEqual(taken, takes_rows_kernel)
                got = qk_norm.fused_qk_gemma_rmsnorm_with_gate(
                    q_gate, k, q_weight, k_weight, 1e-6, HEAD_DIM, 24
                )
                want = _qk_norm_gate(case, 24, rows_kernel=False)
                for name, a, b in zip(("q", "k", "gate"), want, got):
                    self.assertTrue(_bits_equal(a, b), name)


if __name__ == "__main__":
    unittest.main()
