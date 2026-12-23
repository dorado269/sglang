"""Per-token FP8 quantization of long batches on gfx1250: _per_token_group_quant_8bit_rows
against the kernel that takes one group a program, and one quantization for the two input
projections of a GDN layer."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.quantization import fp8_kernel
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.models import qwen3_5
from sglang.srt.utils import is_gfx1250_supported
from sglang.srt.utils.aiter import use_aiter
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(not is_gfx1250_supported(), reason="kernel for gfx1250")

MIN_GROUPS = 2048


def _tokens(rows: int, columns: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, columns, device="cuda", generator=g).bfloat16()
    x[::3] *= 1e-3
    x[rows // 2] = 0
    x[1, columns - 1] = 1e30
    return x


# in_proj and qkv_proj, out_proj, a power of two, a rest that needs padding
@pytest.mark.parametrize("columns", [2560, 6144, 1024, 1344])
@pytest.mark.parametrize("rows", [MIN_GROUPS, MIN_GROUPS + 1, 16384])
def test_rows_kernel_has_the_bits_of_the_group_kernel(rows: int, columns: int) -> None:
    x = _tokens(rows, columns)
    kernel = fp8_kernel._per_token_group_quant_8bit_rows
    with patch.object(
        fp8_kernel, "_per_token_group_quant_8bit_rows", wraps=kernel
    ) as spy:
        spy.__getitem__.side_effect = kernel.__getitem__
        q, scale = fp8_kernel.per_token_group_quant_fp8(x, group_size=columns)
    assert spy.__getitem__.call_count == 1
    with patch.object(fp8_kernel, "_GFX1250_ROWS_MIN_GROUPS", rows + 1):
        q0, scale0 = fp8_kernel.per_token_group_quant_fp8(x, group_size=columns)
    assert torch.equal(q.view(torch.uint8), q0.view(torch.uint8))
    assert torch.equal(scale, scale0)


@pytest.mark.parametrize(
    "rows, columns", [(MIN_GROUPS - 1, 2560), (MIN_GROUPS, 3000), (MIN_GROUPS, 6208)]
)
def test_other_batches_keep_the_group_kernel(rows: int, columns: int) -> None:
    x = _tokens(rows, columns)
    with patch.object(fp8_kernel, "_per_token_group_quant_8bit_rows") as rows_kernel:
        q, scale = fp8_kernel.per_token_group_quant_fp8(x, group_size=columns)
    assert not rows_kernel.mock_calls
    assert scale[rows // 2] < 1e-9 and q[rows // 2].eq(0).all()


def test_gdn_input_projections_share_one_quantization() -> None:
    x = _tokens(300, 2560)
    q0, scale0 = fp8_kernel.per_token_group_quant_fp8(x, group_size=2560)
    layer = SimpleNamespace(
        in_proj_qkvz="qkvz",
        in_proj_ba="ba",
        alt_stream=None,
        _fused_in_proj_weight=None,
        _fused_input_proj_cpu_enabled=SimpleNamespace(value=False),
    )
    calls = []

    def linear(q, scale, proj, *, output_dtype):
        calls.append((q, scale, output_dtype))
        return proj

    with (
        patch.object(qwen3_5, "per_token_fp8_linear_applies", lambda proj: True),
        patch.object(qwen3_5, "apply_per_token_fp8_linear", linear),
    ):
        out = qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj(layer, x)
    assert out == ("qkvz", "ba")
    assert calls[0][0] is calls[1][0] and calls[0][1] is calls[1][1]
    for q, scale, dtype in calls:
        assert torch.equal(q.view(torch.uint8), q0.view(torch.uint8))
        assert torch.equal(scale, scale0) and dtype == torch.bfloat16


@pytest.mark.parametrize("outputs", [16384, 96])
@pytest.mark.parametrize("rows", [300, MIN_GROUPS])
def test_quantized_input_gives_the_linears_own_output(rows: int, outputs: int) -> None:
    """apply_per_token_fp8_linear on the shared (q, scale) against the per-channel FP8
    linear quantizing its own input."""
    if not use_aiter():
        pytest.skip("per-channel FP8 weights need aiter's GEMM on gfx1250")
    x = _tokens(rows, 2560)
    x[1, -1] = 0
    g = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randn(2560, outputs, device="cuda", generator=g)
    linear = SimpleNamespace(
        weight=weight.to(torch.float8_e4m3fn),
        weight_scale=torch.rand(outputs, 1, device="cuda", generator=g) * 1e-3,
        scheme=SimpleNamespace(cutlass_fp8_supported=False),
    )
    own = fp8_utils.apply_fp8_linear(
        x,
        linear.weight,
        linear.weight_scale,
        cutlass_fp8_supported=False,
        use_per_token_if_dynamic=True,
    )
    q, scale = fp8_kernel.per_token_group_quant_fp8(x, group_size=2560)
    shared = fp8_utils.apply_per_token_fp8_linear(
        q, scale, linear, output_dtype=x.dtype
    )
    assert torch.isfinite(own).all() and own.abs().max() > 0
    assert torch.equal(shared, own)
