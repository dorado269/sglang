"""GDN gated RMSNorm with the out_proj per-token FP8 quant folded in for 48 value heads
(_layer_norm_fwd(quant_heads=48), QUANT_ROWS): FP8 bytes and scales must equal the norm
followed by per_token_group_quant_fp8, up to rare rounding ties (the token block reduces
in another layout): at most one FP8 step on at most 1e-4 of the elements."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm, _layer_norm_fwd
from sglang.kernels.ops.attention.fla.utils import gfx1250_kernels
from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen3_5
from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

if is_gfx1250_supported():
    from sglang.kernels.ops.attention.fla import layernorm_gated_gfx1250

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

    y, _, _ = _layer_norm_fwd(
        x, w, None, EPS, z=z, is_rms_norm=True, activation="sigmoid"
    )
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


@pytest.mark.skipif(not is_gfx1250_supported(), reason="kernel for gfx1250")
def test_triton_without_cdna5_keeps_the_triton_fold() -> None:
    gfx1250_kernels.cache_clear()
    try:
        with patch.dict(sys.modules, {layernorm_gated_gfx1250.__name__: None}):
            test_fused_quant_equals_norm_then_quant(40)
            assert gfx1250_kernels("layernorm_gated_gfx1250") is None
    finally:
        gfx1250_kernels.cache_clear()


@pytest.mark.skipif(not is_gfx1250_supported(), reason="kernel for gfx1250")
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
@pytest.mark.parametrize("nv", [NV, 24])
@pytest.mark.parametrize("t", [1, 5, 1024, 8192])
def test_gfx1250_norm_quant_has_the_bits_of_norm_then_quant(
    t: int, nv: int, activation: str
) -> None:
    """A GDN prefill's call: the recurrence's contiguous output and the gate as a view of
    the projection's rows. No element may differ, and the gfx1250 kernel has to run."""
    g = torch.Generator(device="cuda").manual_seed(t)
    x = (torch.randn(t * nv, DV, device="cuda", generator=g) * 0.5).bfloat16()
    rows = torch.randn(t, 16512, device="cuda", generator=g).bfloat16()
    z = rows[:, 10240 : 10240 + nv * DV].unflatten(-1, (nv, DV))
    w = (1.0 + 0.1 * torch.randn(DV, device="cuda", generator=g)).bfloat16()
    args = dict(z=z, is_rms_norm=True, activation=activation)

    y, _, _ = _layer_norm_fwd(x, w, None, EPS, **args)
    q0, s0 = per_token_group_quant_fp8(y.view(t, nv * DV), group_size=nv * DV)
    with patch.object(
        layernorm_gated_gfx1250, "launch", wraps=layernorm_gated_gfx1250.launch
    ) as launch:
        (q1, s1), _, _ = _layer_norm_fwd(x, w, None, EPS, quant_heads=nv, **args)
    launch.assert_called_once()
    assert torch.equal(q1.view(torch.uint8), q0.view(torch.uint8))
    assert torch.equal(s1.flatten(), s0.flatten())


@pytest.mark.skipif(not is_gfx1250_supported(), reason="kernel for gfx1250")
def test_gfx1250_prefill_forward_hands_out_proj_the_quantized_norm() -> None:
    """The layer's prefill forward with only its projections and recurrence replaced."""
    t, hk = 2048, 16
    g = torch.Generator(device="cuda").manual_seed(0)
    qkvz = torch.randn(t, (2 * hk + 2 * NV) * DV, device="cuda", generator=g).bfloat16()
    ba = torch.randn(t, 2 * NV, device="cuda", generator=g).bfloat16()
    core = torch.randn(1, t, NV, DV, device="cuda", generator=g).bfloat16()
    norm = RMSNorm(DV, eps=EPS, dtype=torch.bfloat16, activation="silu").cuda()
    layer = SimpleNamespace(
        _forward_input_proj=lambda hidden_states: (qkvz, ba),
        attn=lambda forward_batch, **kwargs: core,
        norm=norm,
        out_proj="out_proj",
        num_k_heads=hk,
        num_v_heads=NV,
        head_k_dim=DV,
        head_v_dim=DV,
        attn_tp_size=1,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, logical_forward_mode=ForwardMode.EXTEND
    )

    def linear(q, scale, proj, *, output_dtype):
        assert proj == "out_proj" and output_dtype == torch.bfloat16
        return q, scale

    with (
        patch.object(qwen3_5, "per_token_fp8_linear_applies", lambda proj: True),
        patch.object(qwen3_5, "apply_per_token_fp8_linear", linear),
        patch.object(
            layernorm_gated_gfx1250, "launch", wraps=layernorm_gated_gfx1250.launch
        ) as launch,
    ):
        q, scale = qwen3_5.Qwen3_5GatedDeltaNet.forward(layer, qkvz, batch)
    launch.assert_called_once()

    z = qkvz[:, (2 * hk + NV) * DV :].unflatten(-1, (NV, DV))
    y = norm(core.view(-1, DV), z)
    q0, scale0 = per_token_group_quant_fp8(y.view(t, NV * DV), group_size=NV * DV)
    assert torch.equal(q.view(torch.uint8), q0.view(torch.uint8))
    assert torch.equal(scale.flatten(), scale0.flatten())
