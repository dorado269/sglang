"""The one-launch PLE verify convolution of gfx1250 (step windows, depthwise convolution,
activation, residual) against the launches of the other GPUs around torch's conv1d."""

from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.mamba import qwen4_short_conv
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(not is_gfx1250_supported(), reason="path for gfx1250")

BF16 = torch.bfloat16
SLOTS = 40


def _case(requests, channels, taps, dilation, width, state_dtype, rows, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    randn = lambda *shape: torch.randn(shape, device="cuda", generator=g)
    state_len = (taps - 1) * dilation
    slots = torch.randperm(SLOTS - 1, device="cuda", generator=g)[:requests] + 1
    tokens = requests * width
    return dict(
        x=randn(tokens, channels).to(BF16),
        residual=randn(tokens, channels).to(BF16),
        weight=(randn(channels, 1, taps) / 2).to(BF16),
        state=randn(SLOTS, channels, state_len).to(state_dtype),
        state_indices=slots,
        valid=torch.rand(tokens, device="cuda", generator=g) > 0.2,
        width=width,
        dilation=dilation,
        intermediate=torch.full(
            (SLOTS, width, channels, state_len), 7.0, dtype=state_dtype, device="cuda"
        ),
        intermediate_state_indices=slots.flip(0) if rows else None,
    )


def _run(case, gfx1250):
    if case["intermediate"] is not None:
        case = {**case, "intermediate": case["intermediate"].clone()}
    with patch.object(qwen4_short_conv, "_is_gfx1250", gfx1250):
        out = qwen4_short_conv.fused_qwen4_verify_conv(**case)
    return out, case["intermediate"]


@pytest.mark.parametrize(
    "requests, channels, taps, dilation, width, rows, windows",
    [
        # Qwen3.8-Flash-Next: four streams of 2560, kernel 4, dilation 3
        (1, 10240, 4, 3, 4, True, True),
        (12, 10240, 4, 3, 4, True, True),
        (39, 10240, 4, 3, 4, False, True),
        (5, 10240, 4, 3, 4, False, False),
        # channels that do not fill a block, a width beyond the state, no dilation
        (3, 1000, 3, 1, 5, True, True),
        # no state at all
        (3, 1000, 1, 1, 4, True, True),
    ],
)
def test_has_the_bits_of_the_conv1d_path(
    requests, channels, taps, dilation, width, rows, windows
):
    case = _case(requests, channels, taps, dilation, width, BF16, rows)
    if not windows:
        case["intermediate"] = None
    kernel = qwen4_short_conv._qwen4_verify_conv_kernel
    with (
        patch.object(
            qwen4_short_conv, "_qwen4_verify_conv_kernel", wraps=kernel
        ) as spy,
        patch.object(torch.nn.functional, "conv1d") as conv1d,
    ):
        spy.__getitem__.side_effect = kernel.__getitem__
        out, new_windows = _run(case, True)
    assert spy.__getitem__.call_count == 1 and not conv1d.mock_calls
    old_out, old_windows = _run(case, False)
    assert torch.equal(out, old_out)
    assert not windows or torch.equal(new_windows, old_windows)
    assert out[case["valid"]].any() and not out[~case["valid"]].any()


def test_fp32_state_keeps_the_conv1d_path():
    case = _case(3, 1000, 4, 3, 4, torch.float32, True)
    with patch.object(qwen4_short_conv, "_qwen4_verify_conv_kernel") as kernel:
        _run(case, True)
    assert not kernel.mock_calls


def test_graph_replay_follows_its_inputs():
    case = _case(24, 10240, 4, 3, 4, BF16, True)
    qwen4_short_conv.fused_qwen4_verify_conv(**case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = qwen4_short_conv.fused_qwen4_verify_conv(**case)
    for seed in (1, 2):
        new = _case(24, 10240, 4, 3, 4, BF16, True, seed=seed)
        for name in ("x", "residual", "weight", "state", "state_indices", "valid"):
            case[name].copy_(new[name])
        case["intermediate_state_indices"].copy_(new["intermediate_state_indices"])
        case["intermediate"].fill_(7.0)
        graph.replay()
        eager_out, eager_windows = _run(new, True)
        assert torch.equal(out, eager_out)
        assert torch.equal(case["intermediate"], eager_windows)
