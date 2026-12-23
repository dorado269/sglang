"""QSA prefill indexer paths on gfx1250 against the code they replace, bit for
bit.

- Scoring (``triton_qsa_mqa_prefill_relative``): more key tiles per program,
  rows padded to 64 columns and whole-tile stores, against the shared config
  with masked stores: every valid logit, on row chunks of one or more requests,
  widths not a multiple of 16 or 64 and tail tiles; top-k on both.
- Selection (``QSAIndexer.select_prefill_tokens``): the packed-row top-k with
  lengths / offsets / buffers reused across row chunks and the expansion in
  place, with 512 MiB row chunks, against the generic loop at 128 MiB: expanded,
  deferred, and into a caller's buffer.
- The breakable-graph prefill bridge with the selection written into its rows.
- Index q prep: a warp per token from 3072 tokens and no stores to the dump
  rows, against the CTA-per-token kernel that stores every row.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import qsa_mqa
from sglang.kernels.ops.attention.qsa_indexer import qsa_index_q_norm_rope_store
from sglang.srt.layers.attention.qsa import qsa_indexer
from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=240, suite="base-b-test-1-gpu-small-amd")

HEADS, D, RATIO = 4, 128, 4
INDEXER = SimpleNamespace(block_topk=512, token_topk=2048, compress_ratio=RATIO)
SELECTION_WIDTH = INDEXER.token_topk + RATIO - 1


def _gfx1250() -> bool:
    return torch.cuda.is_available() and is_hip() and is_gfx1250_supported()


def _rows(requests):
    """requests: [(prefix, chunk)]; per packed row its request's first compressed
    key, one past its last visible one, its position and its sequence length."""
    starts, ends, positions, lengths, base = [], [], [], [], 0
    for prefix, chunk in requests:
        pos = torch.arange(prefix, prefix + chunk, device="cuda")
        starts.append(torch.full_like(pos, base))
        ends.append(base + (pos + 1) // RATIO)
        positions.append(pos)
        lengths.append(torch.full_like(pos, prefix + chunk))
        base += (prefix + chunk) // RATIO
    return [torch.cat(x).to(torch.int32) for x in (starts, ends, positions, lengths)]


def _scoring_case(requests, row_slice, dtype):
    starts, ends, _, _ = (x[row_slice].contiguous() for x in _rows(requests))
    keys = sum((p + c) // RATIO for p, c in requests)
    q = torch.randn((starts.shape[0], HEADS, D), device="cuda").mul(0.5).to(dtype)
    k = torch.randn((keys, 1, D), device="cuda").mul(0.5).to(dtype)
    return q, k, starts, ends, max((p + c) // RATIO for p, c in requests)


def _batch(requests):
    starts, ends, positions, lengths = _rows(requests)
    keys = int(ends.max())
    fp8 = torch.float8_e4m3fn
    return dict(
        q=torch.randn((starts.shape[0], HEADS, D), device="cuda").mul(0.5).to(fp8),
        compressed_keys=torch.randn((keys, 1, D), device="cuda").mul(0.5).to(fp8),
        row_starts=starts,
        row_ends=ends,
        query_positions=positions,
        sequence_lengths_for_rows=lengths,
        max_row_keys=max((p + c) // RATIO for p, c in requests),
    )


def _generic(fn):
    """``fn`` on the selection and scoring code other GPUs run."""
    with (
        patch.object(qsa_indexer, "_is_gfx1250", False),
        patch.object(qsa_indexer, "_QSA_PREFILL_LOGITS_BUDGET_BYTES", 128 << 20),
        patch.object(qsa_mqa, "_is_gfx1250", return_value=False),
    ):
        return fn()


def _garbage(rows, width):
    return torch.randint(-5, 1 << 20, (rows, width), dtype=torch.int32, device="cuda")


@unittest.skipUnless(_gfx1250(), "the prefill indexer paths run on gfx1250")
class TestQSAPrefillScoring(CustomTestCase):
    def test_against_shared_config(self):
        bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
        cases = {
            "16K on 96K, middle rows": ([(98304, 16000)], slice(7000, 8152), bf16),
            "16K on 96K, middle rows, fp8": ([(98304, 16000)], slice(7000, 8152), fp8),
            "16K on 96K, first rows": ([(98304, 16000)], slice(0, 1152), bf16),
            "width 28575, last rows": ([(98300, 16000)], slice(14976, 16000), bf16),
            "three requests, width 11265": (
                [(40964, 4096), (3001, 1201), (1, 699)],
                slice(None),
                bf16,
            ),
            "two short requests, width 1050": (
                [(3000, 1200), (0, 700)],
                slice(None),
                bf16,
            ),
            "64 rows": ([(98304, 16000)], slice(15900, 15964), bf16),
            "300 rows of a fresh prompt": ([(0, 2048)], slice(1700, 2000), bf16),
            "one row": ([(98304, 16000)], slice(9000, 9001), bf16),
        }
        torch.manual_seed(0)
        for name, (requests, row_slice, dtype) in cases.items():
            with self.subTest(name):
                q, k, starts, ends, width = _scoring_case(requests, row_slice, dtype)
                want = _generic(
                    lambda: qsa_mqa.triton_qsa_mqa_prefill_relative(
                        q, k, starts, ends, width
                    )
                )
                got = qsa_mqa.triton_qsa_mqa_prefill_relative(q, k, starts, ends, width)
                self.assertEqual(got.shape, want.shape)
                self.assertEqual(got.stride(1), 1)
                self.assertEqual(got.stride(0) % 64, 0)
                self.assertLess(got.stride(0) - width, 64)
                lengths = ends - starts
                valid = torch.arange(width, device="cuda")[None] < lengths[:, None]
                same = (got.view(torch.int32) == want.view(torch.int32)) | ~valid
                self.assertTrue(bool(same.all()))
                zeros = torch.zeros_like(lengths)
                self.assertTrue(
                    torch.equal(
                        qsa_fast_topk(got, zeros, lengths, INDEXER.block_topk),
                        qsa_fast_topk(want, zeros, lengths, INDEXER.block_topk),
                    )
                )


@unittest.skipUnless(_gfx1250(), "the prefill indexer paths run on gfx1250")
class TestQSAPrefillSelection(CustomTestCase):
    CASES = {
        "16K on 96K + 1200 on 3000 + 700 on 0": [
            (98304, 16000),
            (3000, 1200),
            (0, 700),
        ],
        "2 x 4K on 40K": [(40960, 4096), (40960, 4096)],
        "fewer than 512 blocks a row": [(0, 1500), (100, 900)],
        "16K on 245K": [(245000, 16000)],
    }

    def test_against_generic_loop(self):
        torch.manual_seed(0)
        for name, requests in self.CASES.items():
            batch = _batch(requests)
            rows, keys = batch["q"].shape[0], batch["max_row_keys"]
            chunk = qsa_indexer._qsa_prefill_row_chunk_size(rows, keys, HEADS)
            generic_chunk = _generic(
                lambda: qsa_indexer._qsa_prefill_row_chunk_size(rows, keys, HEADS)
            )
            self.assertGreaterEqual(chunk, generic_chunk)
            self.assertLessEqual(chunk * keys * 4, 512 << 20)
            for defer in (False, True):
                with self.subTest(name, defer_expansion=defer, chunk=chunk):
                    want = _generic(
                        lambda: QSAIndexer.select_prefill_tokens(
                            INDEXER, **batch, defer_expansion=defer
                        )
                    )
                    got = QSAIndexer.select_prefill_tokens(
                        INDEXER, **batch, defer_expansion=defer
                    )
                    self.assertTrue(torch.equal(got, want))
            with self.subTest(name, into="a caller's buffer"):
                want = _generic(
                    lambda: QSAIndexer.select_prefill_tokens(INDEXER, **batch)
                )
                out = _garbage(rows + 37, SELECTION_WIDTH)
                tail = out[rows:].clone()
                got = QSAIndexer.select_prefill_tokens(INDEXER, **batch, out=out)
                self.assertEqual(got.data_ptr(), out.data_ptr())
                self.assertTrue(torch.equal(out[:rows], want))
                self.assertTrue(torch.equal(out[rows:], tail))
                wrong = _garbage(rows, SELECTION_WIDTH + 1)
                got = QSAIndexer.select_prefill_tokens(INDEXER, **batch, out=wrong)
                self.assertNotEqual(got.data_ptr(), wrong.data_ptr())
                self.assertTrue(torch.equal(got, want))

    def test_breakable_graph_bridge(self):
        from sglang.srt.models import qwen4_exp

        class Layer:
            def __init__(self, batch, honour_out=True):
                self.batch, self.honour_out = batch, honour_out
                self._qsa_prefill_topk_bridges = []
                self.results = []

            def _compute_qsa_topk_indices_eager(
                self, hidden_states, positions, forward_batch, out=None
            ):
                topk = QSAIndexer.select_prefill_tokens(
                    INDEXER, **self.batch, out=out if self.honour_out else None
                )
                self.results.append(topk)
                return topk

        live_batch = SimpleNamespace(forward_batch=None)
        torch.manual_seed(1)
        for name, requests, bucket in (
            ("16K on 96K, bucket 16384", [(98301, 16000)], 16384),
            (
                "8K on 96K + 300 on 2000, bucket 8704",
                [(98304, 8192), (2000, 300)],
                8704,
            ),
            ("2K on 96K, bucket = tokens", [(98304, 2048)], 2048),
            ("fewer than 512 blocks a row, bucket 768", [(0, 700)], 768),
        ):
            batch = _batch(requests)
            rows = batch["q"].shape[0]
            want = torch.zeros(
                (bucket, SELECTION_WIDTH), dtype=torch.int32, device="cuda"
            )
            want[:rows] = QSAIndexer.select_prefill_tokens(INDEXER, **batch)
            hidden = torch.empty((bucket, 1), device="cuda")
            with patch.object(
                qwen4_exp, "get_tc_piecewise_forward_context", return_value=live_batch
            ):
                with self.subTest(name, bridge="in place"):
                    layer, bridge = Layer(batch), _garbage(bucket, SELECTION_WIDTH)
                    qwen4_exp._breakable_qsa_indexer(layer, hidden, None, bridge)
                    self.assertEqual(layer.results[0].data_ptr(), bridge.data_ptr())
                    self.assertTrue(torch.equal(bridge, want))
                with self.subTest(name, bridge="selection elsewhere"):
                    layer = Layer(batch, honour_out=False)
                    bridge = _garbage(bucket, SELECTION_WIDTH)
                    qwen4_exp._breakable_qsa_indexer(layer, hidden, None, bridge)
                    self.assertTrue(torch.equal(bridge, want))
                with self.subTest(name, bridge="first run allocates it"):
                    layer = Layer(batch)
                    qwen4_exp._breakable_qsa_indexer(layer, hidden, None, None)
                    self.assertEqual(len(layer._qsa_prefill_topk_bridges), 1)
                    self.assertTrue(
                        torch.equal(layer._qsa_prefill_topk_bridges[0], want)
                    )


NUM_Q_HEADS, RING, EPS = 4, 8, 1e-6


def _q_prep_case(tokens, num_axes, rotary_dim, seed, num_q_heads=NUM_Q_HEADS):
    """An extend chunk: tokens before the request's pending tail (the last
    partial compression group) store into the dump rows [0, RING), the tail into
    the request's ring; ``distinct``: every token into a row of its own past
    the dump rows instead."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    base = int(torch.randint(0, 150000, (1,), generator=g, device="cuda"))
    pos = base + torch.arange(tokens, device="cuda")
    qk = torch.randn((tokens, (num_q_heads + 1) * D), device="cuda", generator=g)
    offsets = torch.tensor((0, 7, 13)[:num_axes], device="cuda")
    pending = pos >= (int(pos[-1]) + 1) // RATIO * RATIO
    extend_slots = torch.where(pending, 5 * RING + pos % RING, pos % RING)
    distinct_slots = RING + torch.randperm(tokens + 64, device="cuda", generator=g)
    slots_count = max(16 * RING, tokens + 64 + RING)
    return dict(
        qk=qk.mul(2).to(torch.bfloat16),
        positions=pos[None] + offsets[:, None],
        cos_sin=torch.randn((262144, rotary_dim), device="cuda", generator=g),
        axis_map=(torch.arange(rotary_dim // 2, device="cuda") % num_axes).to(
            torch.int32
        ),
        weight=torch.randn(D, device="cuda", generator=g).mul(0.1).to(torch.bfloat16),
        slots={"extend": extend_slots, "distinct": distinct_slots[:tokens]},
        key_state=torch.randn((slots_count, D), device="cuda", generator=g)
        .mul(2)
        .to(torch.bfloat16),
        rope_buffer=torch.randint(
            0, 262144, (slots_count, 3), device="cuda", generator=g
        ),
        num_q_heads=num_q_heads,
        rotary_dim=rotary_dim,
    )


def _q_prep(c, geometry, is_neox, heads_padded, **kwargs):
    key_state, rope_buffer = c["key_state"].clone(), c["rope_buffer"].clone()
    q = qsa_index_q_norm_rope_store(
        c["qk"],
        c["positions"],
        c["cos_sin"],
        c["axis_map"],
        c["weight"],
        c["slots"][geometry],
        key_state,
        rope_buffer,
        c["num_q_heads"],
        c["rotary_dim"],
        EPS,
        is_neox,
        q_heads_padded=heads_padded,
        **kwargs,
    )
    return q, key_state, rope_buffer


@unittest.skipUnless(_gfx1250(), "the prefill indexer paths run on gfx1250")
class TestQSAIndexQPrep(CustomTestCase):
    def test_against_cta_per_token(self):
        cases = (
            (tokens, axes_rotary, is_neox, heads, geometry)
            for tokens in (16000, 3072, 3071, 37)
            for axes_rotary in ((3, 64), (1, 128))
            for is_neox in (True, False)
            for heads in ((4, 4), (3, 4), (4, 8))
            for geometry in ("extend", "distinct")
        )
        for seed, (tokens, (axes, rotary), is_neox, heads, geometry) in enumerate(
            cases
        ):
            with self.subTest(
                tokens=tokens,
                axes=axes,
                rotary_dim=rotary,
                neox=is_neox,
                heads=heads,
                geometry=geometry,
            ):
                c = _q_prep_case(tokens, axes, rotary, seed, heads[0])
                want = _q_prep(c, geometry, is_neox, heads[1])
                got = _q_prep(
                    c,
                    geometry,
                    is_neox,
                    heads[1],
                    store_from=RING,
                    warp_per_token=True,
                )
                self.assertTrue(
                    torch.equal(want[0].view(torch.int16), got[0].view(torch.int16))
                )
                for name, before, a, b in (
                    ("raw-K rows", c["key_state"], want[1], got[1]),
                    ("RoPE rows", c["rope_buffer"], want[2], got[2]),
                ):
                    self.assertTrue(torch.equal(a[RING:], b[RING:]), name)
                    self.assertTrue(torch.equal(b[:RING], before[:RING]), name)


if __name__ == "__main__":
    unittest.main()
