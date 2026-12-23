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
            override = patch.object(
                sparse_attn, "_get_best_config", lambda *a, **kw: config
            )
            with override:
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


if __name__ == "__main__":
    unittest.main()
