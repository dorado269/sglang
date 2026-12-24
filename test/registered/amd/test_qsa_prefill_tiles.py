"""QSA sparse prefill attention: every tile the GPU's table can pick agrees with an
fp64 softmax over the same selected tokens as closely as the generic tile does.

A tile (tokens per softmax block, warps, stages) changes the order in which the
running softmax is summed, so outputs of two tiles differ in the last bits.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.qsa import sparse_attn
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd")

Q_HEADS, KV_HEADS, HEAD_DIM = 24, 2, 256
TOPK, RATIO = 2048, 4
SCALE = HEAD_DIM**-0.5
GENERIC = (16, 1, 2)


def _selection(visible):
    """Per row: up to TOPK // RATIO blocks of its visible tokens in random order,
    then the incomplete last block, then -1."""
    rows, blocks = visible.shape[0], TOPK // RATIO
    whole = (visible // RATIO)[:, None]
    order = torch.rand(rows, int(whole.max()), device="cuda")
    order.masked_fill_(torch.arange(order.shape[1], device="cuda")[None] >= whole, 2)
    picked = order.argsort(dim=1)[:, :blocks]
    picked = torch.nn.functional.pad(picked, (0, blocks - picked.shape[1]))
    cols = torch.arange(TOPK + RATIO - 1, device="cuda")[None]
    in_blocks = cols < whole.clamp(max=blocks) * RATIO
    tail = whole * RATIO + cols - whole.clamp(max=blocks) * RATIO
    tokens = picked.gather(
        1, (cols // RATIO).clamp(max=blocks - 1).expand(rows, -1)
    ) * RATIO + (cols % RATIO)
    return torch.where(
        in_blocks, tokens, torch.where(tail < visible[:, None], tail, -1)
    ).to(torch.int32)


def _reference(q, k, v, rows_of_kv, rows):
    """fp64 attention of the sampled query rows over rows_of_kv (-1: not attended)."""
    out = []
    for row in rows.tolist():
        kv_rows = rows_of_kv[row][rows_of_kv[row] >= 0].long()
        keys, values = (x[kv_rows].double().transpose(0, 1) for x in (k, v))
        query = q[row].double().view(KV_HEADS, -1, HEAD_DIM)
        weights = torch.softmax(query @ keys.transpose(1, 2) * SCALE, dim=-1)
        out.append((weights @ values).flatten(0, 1))
    return torch.stack(out)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestQSAPrefillTiles(CustomTestCase):
    def _check(self, run, reference, rows):
        def error(config):
            tile = patch.object(
                sparse_attn, "_get_best_config", lambda *a, **kw: config
            )
            generic_kernel = patch.object(
                sparse_attn, "_use_sparse_prefill_tdm", lambda *a, **kw: False
            )
            with tile, generic_kernel:
                out = run()[rows].double()
            return float((out - reference).norm() / reference.norm())

        generic = error(GENERIC)
        fresh_and_cached = {
            config for f in (False, True) for _, config in sparse_attn._config_table(f)
        }
        for config in sorted(fresh_and_cached):
            with self.subTest(tile=config):
                self.assertLess(error(config), 1.1 * generic)
        self.assertLess(generic, 1e-2)

    def test_cached_context_in_the_fp8_pool(self):
        torch.manual_seed(0)
        prefix, rows = 3001, 700
        length, slots = prefix + rows, 8192
        q = torch.randn(rows, Q_HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
        k, v = (
            torch.randn(slots, KV_HEADS, HEAD_DIM, device="cuda").to(
                torch.float8_e4m3fn
            )
            for _ in range(2)
        )
        table = torch.randperm(slots, device="cuda")[None, :length].to(torch.int32)
        indices = _selection(torch.arange(prefix + 1, length + 1, device="cuda"))
        sampled = torch.arange(0, rows, 37, device="cuda")
        slot_rows = torch.where(indices >= 0, table[0][indices.clamp(min=0).long()], -1)
        self._check(
            lambda: sparse_attn.sparse_gqa_paged_prefill_triton(
                q,
                k,
                v,
                table,
                indices,
                torch.tensor([0, rows], device="cuda", dtype=torch.int32),
                torch.tensor([length], device="cuda", dtype=torch.int32),
                SCALE,
                max_q=rows,
            ),
            _reference(q, k, v, slot_rows, sampled),
            sampled,
        )

    def test_fresh_prompt(self):
        torch.manual_seed(1)
        rows = 2600
        q = torch.randn(rows, Q_HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
        k, v = (
            torch.randn(rows, KV_HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
            for _ in range(2)
        )
        indices = _selection(torch.arange(1, rows + 1, device="cuda"))
        sampled = torch.arange(0, rows, 131, device="cuda")
        self._check(
            lambda: sparse_attn.sparse_gqa_fwd_interface_triton(
                q,
                k,
                v,
                rows,
                indices,
                torch.tensor([0, rows], device="cuda", dtype=torch.int32),
                SCALE,
            ),
            _reference(q, k, v, indices, sampled),
            sampled,
        )


class _Batch:
    """Requests of ``news[i]`` query rows behind ``prefixes[i]`` cached tokens."""

    def __init__(self, prefixes, news, kv_dtype=torch.float8_e4m3fn):
        torch.manual_seed(2)
        lengths = [p + n for p, n in zip(prefixes, news)]
        self.rows, self.longest = sum(news), max(news)
        slots = max(lengths) + 1000
        self.q = torch.randn(self.rows, Q_HEADS, HEAD_DIM, device="cuda").to(
            torch.bfloat16
        )
        self.k, self.v = (
            torch.randn(slots, KV_HEADS, HEAD_DIM, device="cuda").to(kv_dtype)
            for _ in range(2)
        )
        self.table = torch.stack(
            [torch.randperm(slots, device="cuda")[: max(lengths)] for _ in news]
        ).to(torch.int32)
        visible = torch.cat(
            [torch.arange(p + 1, p + n + 1) for p, n in zip(prefixes, news)]
        )
        self.indices = _selection(visible.cuda())
        starts = [sum(news[:i]) for i in range(len(news) + 1)]
        self.cu_q = torch.tensor(starts, device="cuda", dtype=torch.int32)
        self.lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        request = torch.repeat_interleave(torch.arange(len(news)), torch.tensor(news))
        self.slot_rows = torch.where(
            self.indices >= 0,
            self.table[request.cuda()].gather(1, self.indices.clamp(min=0).long()),
            -1,
        )

    def run(self, **kwargs):
        return sparse_attn.sparse_gqa_paged_prefill_triton(
            self.q,
            self.k,
            self.v,
            self.table,
            self.indices,
            self.cu_q,
            self.lengths,
            SCALE,
            max_q=self.longest,
            **kwargs,
        )

    def worst_row_error(self, out, rows):
        reference = _reference(self.q, self.k, self.v, self.slot_rows, rows)
        error = (out[rows].double() - reference).flatten(1).norm(dim=1)
        return float((error / reference.flatten(1).norm(dim=1)).max())


def _spy():
    module = sparse_attn._sparse_prefill_tdm_module()
    return patch.object(module, "sparse_prefill_tdm", wraps=module.sparse_prefill_tdm)


@unittest.skipUnless(
    torch.cuda.is_available()
    and sparse_attn.is_gfx1250_supported()
    and sparse_attn._sparse_prefill_tdm_module() is not None,
    "the TDM kernel runs on gfx1250 with Gluon's cdna5 ops",
)
class TestQSASparsePrefillTDMAccuracy(CustomTestCase):
    def test_against_fp64(self):
        """The generic kernel's bits, and its distance from fp64, on both sides of the row
        count at which the kernels change."""
        for name, prefixes, news, mover in (
            ("255 rows", [5000], [255], False),
            ("256 rows", [5000], [256], True),
            ("long cached context", [120000], [600], True),
            ("short and fresh requests", [5000, 700, 0], [400, 300, 130], True),
            ("eight requests", [3000 + 7 * i for i in range(8)], [90] * 8, True),
        ):
            with self.subTest(name):
                batch = _Batch(prefixes, news)
                with _spy() as kernel:
                    out = batch.run()
                    self.assertEqual(kernel.called, mover)
                    self.assertTrue(torch.equal(out, batch.run()))
                no_mover = patch.object(
                    sparse_attn, "_use_sparse_prefill_tdm", lambda *a, **kw: False
                )
                with no_mover:
                    self.assertTrue(torch.equal(out, batch.run()))
                rows = torch.arange(0, batch.rows, 3, device="cuda")
                self.assertLess(batch.worst_row_error(out, rows), 1e-2)

    def test_the_models_call(self):
        """The operands of the model's extend of 3616 tokens behind 16384 cached ones:
        int64 row bounds, 2051 int32 indices a row, an fp8 pool larger than the request
        and the caller's output buffer."""
        batch = _Batch([16384], [3616])
        batch.cu_q = batch.cu_q.to(torch.int64)
        self.assertEqual(batch.indices.shape, (3616, 2051))
        out = torch.empty_like(batch.q)
        with _spy() as kernel:
            self.assertIs(batch.run(out=out), out)
            self.assertTrue(kernel.called)
        generic_kernel = patch.object(
            sparse_attn, "_use_sparse_prefill_tdm", lambda *a, **kw: False
        )
        with generic_kernel:
            self.assertTrue(torch.equal(out, batch.run()))

    def test_other_pools_and_cards_keep_the_generic_kernel(self):
        bf16 = _Batch([3000], [600], kv_dtype=torch.bfloat16)
        with _spy() as kernel:
            out = bf16.run()
            self.assertFalse(kernel.called)
        rows = torch.arange(0, 600, 13, device="cuda")
        self.assertLess(bf16.worst_row_error(out, rows), 1e-2)
        fp8 = _Batch([3000], [600])
        for name, value in (
            ("_is_gfx1250", False),
            ("is_batch_invariant_mode_enabled", True),
        ):
            setting = patch.object(sparse_attn, name, lambda value=value: value)
            with self.subTest(name), setting, _spy() as kernel:
                fp8.run()
                self.assertFalse(kernel.called)


if __name__ == "__main__":
    unittest.main()
