"""QSA extend attention never waits on the GPU, and its output is bit-identical to
the kernel run on lengths uploaded from the host.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import graph_utils
from sglang.srt.layers.attention.qsa import sparse_attn
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.mem_cache_utils import routed
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd")

Q_HEADS, KV_HEADS, HEAD_DIM, TOPK = 24, 2, 256, 512
SCALE = HEAD_DIM**-0.5
# (cached prefix, new tokens) of each request.
BATCHES = {
    "one request": [(3001, 700)],
    "requests of different lengths": [(3001, 300), (0, 513), (75, 40)],
    "no prefix": [(0, 600), (0, 90)],
}


def _int32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _rows(*shape):
    return torch.randn(*shape, device="cuda").to(torch.bfloat16)


class _Case:
    """A pool holding every request's prefix in shuffled slots, and the inputs of
    one extend, whose q, K and V carry padded_rows of attention DP padding."""

    def __init__(self, requests, padded_rows):
        self.extend_lens = [new for _, new in requests]
        self.seq_lens = [prefix + new for prefix, new in requests]
        self.rows = rows = sum(self.extend_lens)
        self.fresh = self.seq_lens == self.extend_lens
        slots = sum(self.seq_lens) + 1
        self.pool_k, self.pool_v = (
            _rows(slots, KV_HEADS, HEAD_DIM).to(torch.float8_e4m3fn) for _ in range(2)
        )
        self.table = torch.zeros(
            len(requests), max(self.seq_lens), dtype=torch.int32, device="cuda"
        )
        order = (torch.randperm(slots - 1, device="cuda") + 1).split(self.seq_lens)
        for row, request_slots in zip(self.table, order):
            row[: len(request_slots)] = request_slots
        new_slots = [s[prefix:] for s, (prefix, _) in zip(order, requests)]
        padding = torch.zeros(padded_rows, dtype=torch.int64, device="cuda")
        self.indices = torch.cat(
            [
                (
                    torch.rand(new, TOPK, device="cuda")
                    * torch.arange(prefix + 1, prefix + new + 1, device="cuda")[:, None]
                ).to(torch.int32)
                for prefix, new in requests
            ]
        )
        self.q = _rows(rows + padded_rows, Q_HEADS * HEAD_DIM)
        self.k, self.v = (
            _rows(rows + padded_rows, KV_HEADS, HEAD_DIM) for _ in range(2)
        )

        self.backend = QwenSparseAttnBackend()
        self.backend.token_to_kv_pool = routed(
            SimpleNamespace(
                set_kv_buffer=self._store,
                get_key_buffer=lambda layer_id: self.pool_k,
                get_value_buffer=lambda layer_id: self.pool_v,
            )
        )
        self.backend.req_to_token_pool = SimpleNamespace(req_to_token=self.table)
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            token_to_kv_pool=self.backend.token_to_kv_pool,
            seq_lens=torch.tensor(self.seq_lens, device="cuda"),
            seq_lens_cpu=torch.tensor(self.seq_lens),
            extend_seq_lens=_int32(self.extend_lens),
            extend_seq_lens_cpu=self.extend_lens,
            req_pool_indices=torch.arange(len(requests), device="cuda"),
            out_cache_loc=torch.cat([*new_slots, padding]),
        )
        self.layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Q_HEADS,
            tp_k_head_num=KV_HEADS,
            tp_v_head_num=KV_HEADS,
            head_dim=HEAD_DIM,
            qk_head_dim=HEAD_DIM,
            v_head_dim=HEAD_DIM,
            is_cross_attention=False,
            scaling=SCALE,
        )

    def _store(self, layer, loc, k, v):
        # Slot 0 takes the padding rows.
        for cache, new in ((self.pool_k, k), (self.pool_v, v)):
            cache[loc] = new.to(cache.dtype)

    def run(self, save_kv_cache=True, **kwargs):
        return self.backend.forward_extend(
            self.q,
            self.k,
            self.v,
            self.layer,
            self.batch,
            save_kv_cache=save_kv_cache,
            topk_indices=self.indices,
            **kwargs,
        )

    def expected(self):
        """The kernel on host-built lengths, over the pool the extend filled."""
        q = self.q[: self.rows].view(-1, Q_HEADS, HEAD_DIM)
        cu_q = _int32([0, *torch.tensor(self.extend_lens).cumsum(0).tolist()])
        if self.fresh:
            out = sparse_attn.sparse_gqa_fwd_interface_triton(
                q,
                self.k[: self.rows],
                self.v[: self.rows],
                max(self.seq_lens),
                self.indices,
                cu_q,
                SCALE,
            )
        else:
            out = sparse_attn.sparse_gqa_paged_prefill_triton(
                q,
                self.pool_k,
                self.pool_v,
                self.table,
                self.indices,
                cu_q,
                _int32(self.seq_lens),
                SCALE,
                max_q=max(self.extend_lens),
            )
        padding = len(self.q) - self.rows
        return torch.nn.functional.pad(out.flatten(1), (0, 0, 0, padding))


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestQSAPrefillSyncFree(CustomTestCase):
    def _sync_free(self, run):
        torch.cuda.set_sync_debug_mode("error")
        try:
            return run()
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def _each_case(self, check):
        torch.manual_seed(0)
        for name, requests in BATCHES.items():
            for padded_rows in (0, 5):
                with self.subTest(batch=name, padded_rows=padded_rows):
                    check(_Case(requests, padded_rows))

    def test_extend_matches_host_built_lengths(self):
        def check(case):
            out = self._sync_free(case.run)
            self.assertTrue(torch.equal(out, case.expected()))

        self._each_case(check)

    def test_packed_fallback(self):
        """save_kv_cache=False packs each request's context; same tokens, so the
        same bits once the pool holds the new ones."""

        def check(case):
            if case.fresh:
                return
            case.run()
            out = self._sync_free(lambda: case.run(save_kv_cache=False))
            self.assertTrue(torch.equal(out, case.expected()))

        self._each_case(check)

    def test_output_lands_in_the_callers_buffer(self):
        """A cached-prefix extend writes _attn_output itself, gate included, and
        leaves the rows past its own alone."""

        def check(case):
            rows = len(case.q)
            gate = _rows(*case.q.shape)
            expected = case.run(output_gate=gate)
            buffer = torch.full((rows + 3, case.q.shape[1]), 7).to(case.q)
            case.batch._attn_output = buffer[:rows]
            out = self._sync_free(lambda: case.run(output_gate=gate))
            self.assertTrue(torch.equal(out, expected))
            self.assertTrue(bool((buffer[rows:] == 7).all()))
            in_place = not case.fresh and rows == case.rows
            self.assertEqual(out.data_ptr() == buffer.data_ptr(), in_place)

        self._each_case(check)

    def test_padded_batch_returns_the_buffer_the_kernel_wrote(self):
        """The caller that narrows a padded extend to its real rows gets them in
        its own buffer, without a copy, and zeroes the rest."""

        def check(case):
            if case.fresh or len(case.q) == case.rows:
                return
            case.batch.positions = torch.arange(len(case.q), device="cuda")
            case.batch._attn_output, case.batch.mha_return_lse = None, False
            forward, returned = case.backend.forward, []
            case.backend.forward = lambda *a, **kw: (
                returned.append(forward(*a, **kw)) or returned[-1]
            )
            with patch.object(
                graph_utils, "get_attn_backend", return_value=case.backend
            ):
                out = self._sync_free(
                    lambda: graph_utils._attention_on_real_rows(
                        case.layer,
                        case.rows,
                        case.q,
                        case.k,
                        case.v,
                        case.batch,
                        True,
                        topk_indices=case.indices,
                    )
                )
            self.assertEqual(returned[0].data_ptr(), out.data_ptr())
            self.assertTrue(torch.equal(out, case.expected()))

        self._each_case(check)


if __name__ == "__main__":
    unittest.main()
