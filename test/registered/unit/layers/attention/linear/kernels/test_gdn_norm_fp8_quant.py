"""GDN gated RMSNorm with the out_proj per-token FP8 quant folded in for 48 value heads
(_layer_norm_fwd(quant_heads=48), QUANT_ROWS): FP8 bytes and scales must equal the norm
followed by per_token_group_quant_fp8, up to rare rounding ties (the token block reduces
in another layout): at most one FP8 step on at most 1e-4 of the elements."""

import pytest
import torch

from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and is_hip()
        and (is_gfx95_supported() or is_gfx1250_supported())
    ),
    reason="per-token FP8 out_proj input: ROCm gfx950 / gfx1250",
)

NV, DV = 48, 128
EPS = 1e-6


@pytest.mark.parametrize("t", [4, 8, 16, 40, 96, 256])
def test_fused_quant_equals_norm_then_quant(t: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(t)
    x = (torch.randn(t * NV, DV, device="cuda", generator=g) * 0.5).bfloat16()
    # z as the GDN verify passes it: a strided [T, 48, 128] view of the in_proj rows.
    rows = torch.randn(t, 16512, device="cuda", generator=g).bfloat16()
    z = rows[:, 10240 : 10240 + NV * DV].unflatten(-1, (NV, DV))
    w = (1.0 + 0.1 * torch.randn(DV, device="cuda", generator=g)).bfloat16()

    y, _, _ = _layer_norm_fwd(x, w, None, EPS, z=z, is_rms_norm=True, activation="sigmoid")
    q0, s0 = per_token_group_quant_fp8(y.view(t, NV * DV), group_size=NV * DV)
    (q1, s1), _, _ = _layer_norm_fwd(
        x, w, None, EPS, z=z, is_rms_norm=True, activation="sigmoid", quant_heads=NV
    )
    torch.testing.assert_close(s1.view(-1), s0.view(-1), rtol=0, atol=0)
    a, b = q0.float(), q1.float()
    diff = (a - b).abs()
    one_step = diff <= torch.maximum(a.abs(), b.abs()) / 8 + 2.0**-9
    assert bool(one_step.all())
    assert int((diff > 0).sum()) <= max(1, int(1e-4 * diff.numel()))
