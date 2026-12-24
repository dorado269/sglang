"""Row argmax and FP32 cast of large logits on gfx1250, on the shapes of a target verify."""

from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.activation import softcap
from sglang.kernels.ops.sampling import argmax
from sglang.kernels.ops.speculative import topk1
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(not is_gfx1250_supported(), reason="path for gfx1250")

VOCAB = 248320


def _first_maximum(logits: torch.Tensor) -> torch.Tensor:
    return logits.float().eq(logits.float().amax(1, keepdim=True)).int().argmax(1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [36, 96, 400, 668])
def test_large_batches_split_each_row(rows: int, dtype: torch.dtype) -> None:
    # BF16 logits tie often; row 0 ties across splits, row 1 is all -inf but one column.
    logits = (torch.randn(rows, VOCAB + 64, device="cuda") * 3).bfloat16().to(dtype)
    logits = logits[:, :VOCAB]
    logits[0, [9000, 200000]] = 100
    logits[1] = -float("inf")
    logits[1, VOCAB - 1] = -5
    kernel = topk1._draft_topk1_partial_argmax_kernel
    with patch.object(topk1, "_draft_topk1_partial_argmax_kernel", wraps=kernel) as spy:
        spy.__getitem__.side_effect = kernel.__getitem__
        got = argmax(logits)
    assert spy.__getitem__.call_count == 1
    assert got.dtype == torch.int64 and got.shape == (rows,)
    assert torch.equal(got, _first_maximum(logits))
    assert got[0] == 9000 and got[1] == VOCAB - 1


def test_small_batches_keep_torch_argmax() -> None:
    logits = torch.randn(32, VOCAB, device="cuda")
    with patch.object(topk1, "_draft_topk1_partial_argmax_kernel") as kernel:
        got = argmax(logits)
    assert not kernel.mock_calls
    assert torch.equal(got, _first_maximum(logits))


@pytest.mark.parametrize("rows, columns", [(1, 1), (3, 2047), (3, 2049), (170, VOCAB)])
def test_cast_covers_every_logit(rows: int, columns: int) -> None:
    logits = torch.randn(rows, columns, device="cuda").bfloat16()
    padded = torch.full((rows * columns + 8,), 7.0, device="cuda")
    out = softcap.cast_to_float32_logits(
        logits, padded[: rows * columns].view(rows, columns)
    )
    assert torch.equal(out, logits.float())
    assert padded[rows * columns :].eq(7).all()
