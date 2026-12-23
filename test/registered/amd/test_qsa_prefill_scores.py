"""QSA prefill scores on gfx1250: the Gluon kernel gives the generic Triton kernel's bits
in every row's own window, and the block selection does not depend on which one ran."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import qsa_mqa
from sglang.srt.layers.attention.qsa import qsa_indexer
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd")

HEADS, HEAD_DIM, RATIO = 4, 128, 4
# None with a Triton that lacks Gluon's gfx1250 (cdna5) ops.
qsa_mqa_gluon = qsa_mqa._gluon_scores()


def _batch(prefixes, news, dtype):
    """q, k, row starts / ends in k, logical positions and lengths of the rows, width."""
    torch.manual_seed(3)
    lengths = [p + n for p, n in zip(prefixes, news)]
    blocks = [length // RATIO for length in lengths]
    q = torch.randn(sum(news), HEADS, HEAD_DIM, device="cuda").to(dtype)
    k = torch.randn(sum(blocks), 1, HEAD_DIM, device="cuda").to(dtype)
    positions = torch.cat([torch.arange(p, p + n) for p, n in zip(prefixes, news)])
    counts = torch.tensor(news)
    first = torch.tensor([sum(blocks[:i]) for i in range(len(news))])
    starts = first.repeat_interleave(counts)
    ends = starts + (positions + 1) // RATIO
    rows = torch.tensor(lengths).repeat_interleave(counts)
    ints = (x.to(torch.int32).cuda() for x in (starts, ends, rows))
    starts, ends, rows = ints
    return q, k, starts, ends, positions.cuda(), rows, max(blocks)


def _spy():
    return patch.object(
        qsa_mqa_gluon,
        "launch_qsa_prefill_scores",
        wraps=qsa_mqa_gluon.launch_qsa_prefill_scores,
    )


def _generic():
    return patch.object(
        qsa_mqa_gluon, "can_launch_qsa_prefill_scores", lambda *a: False
    )


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx1250_supported() and qsa_mqa_gluon is not None,
    "the Gluon scorer runs on gfx1250 with Gluon's cdna5 ops",
)
class TestQSAPrefillScores(CustomTestCase):
    def test_same_bits_as_the_generic_kernel(self):
        for prefixes, news in (
            ([60000], [777]),
            ([60000], [4096]),
            # Requests meet inside a block of rows; the last rows are few.
            ([9000, 30000, 0, 20001], [700, 333, 900, 5]),
            # Several requests in every block of rows, one without a complete block.
            ([40000 + i for i in range(60)] + [0], [5] * 60 + [2]),
        ):
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                with self.subTest(news=news[:4], dtype=dtype):
                    q, k, starts, ends, _, _, width = _batch(prefixes, news, dtype)
                    args = (q, k, starts, ends, width)
                    kernel = _spy()
                    with (
                        kernel as launched,
                        patch.object(qsa_mqa_gluon, "_MIN_SCORES", 1),
                    ):
                        out = qsa_mqa.triton_qsa_mqa_prefill_relative(*args)
                    self.assertTrue(launched.called)
                    with _generic():
                        expected = qsa_mqa.triton_qsa_mqa_prefill_relative(*args)
                    self.assertEqual(out.shape, expected.shape)
                    column = torch.arange(width, device="cuda")[None]
                    window = column < (ends - starts)[:, None]
                    self.assertTrue(torch.equal(out[window], expected[window]))

    def test_same_selection(self):
        """Through the indexer's selection, the model's way in: one request in one slice
        whose width is no multiple of 64, and two requests in one batch."""
        indexer = SimpleNamespace(token_topk=2048, compress_ratio=RATIO, block_topk=512)
        for prefixes, news in (([16384], [3616]), ([30000, 60001], [1500, 1300])):
            q, k, starts, ends, positions, lengths, width = _batch(
                prefixes, news, torch.bfloat16
            )

            def select():
                return qsa_indexer.QSAIndexer.select_prefill_tokens(
                    indexer, q, k, starts, ends, positions, lengths, max_row_keys=width
                )

            with self.subTest(news=news):
                with _spy() as kernel:
                    out = select()
                    self.assertTrue(kernel.called)
                slices = patch.object(
                    qsa_indexer, "_QSA_PREFILL_LOGITS_BUDGET_BYTES", 128 * 1024 * 1024
                )
                with _generic(), slices:
                    self.assertTrue(torch.equal(out, select()))

    def test_dispatch(self):
        """Few scores and other GPUs stay on the generic kernel."""
        for rows, prefix, launches in ((16, 60000, False), (2048, 60000, True)):
            with self.subTest(rows=rows), _spy() as kernel:
                args = _batch([prefix], [rows], torch.bfloat16)
                qsa_mqa.triton_qsa_mqa_prefill_relative(*args[:4], args[-1])
                self.assertEqual(kernel.called, launches)
        with _spy() as kernel, patch.object(qsa_mqa, "_is_gfx1250", lambda: False):
            qsa_mqa.triton_qsa_mqa_prefill_relative(*args[:4], args[-1])
            self.assertFalse(kernel.called)


if __name__ == "__main__":
    unittest.main()
