"""fused_sigmoid_mul with the per-token FP8 output (quant=True, and the copy attached
inside per_token_fp8_gate_output): FP8 bytes and scales must equal the unfused sigmoid-mul
followed by per_token_group_quant_fp8, for bf16 and FP8 attention output."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.elementwise import elementwise as ew
from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
from sglang.srt.layers.attention import graph_utils
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and is_hip()
        and (is_gfx95_supported() or is_gfx1250_supported())
    ),
    reason="per-token FP8 gate output: ROCm gfx950 / gfx1250",
)

HEADS, DIM = 24, 256
HID = HEADS * DIM
TS = [1, 4, 16, 40, 128, 256]


def _inputs(t: int, fp8_attn: bool):
    g = torch.Generator(device="cuda").manual_seed(t)
    attn = (torch.randn(t, HID, device="cuda", generator=g) * 0.7).bfloat16()
    if fp8_attn:
        attn = attn.to(torch.float8_e4m3fn)
    # q | gate interleaved per head: the gate is a strided 3D view.
    qg = torch.randn(t, HEADS, 2 * DIM, device="cuda", generator=g).bfloat16()
    return attn, qg[:, :, DIM:]


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.view(torch.uint8)


@pytest.mark.parametrize("fp8_attn", [False, True])
@pytest.mark.parametrize("t", TS)
def test_quant_equals_sigmoid_mul_then_quant(t: int, fp8_attn: bool) -> None:
    attn, gate = _inputs(t, fp8_attn)
    inplace = not fp8_attn
    y = ew.fused_sigmoid_mul(attn.clone(), gate, inplace=inplace)
    q0, s0 = per_token_group_quant_fp8(y, group_size=HID)
    q1, s1 = ew.fused_sigmoid_mul(attn, gate, quant=True)
    assert torch.equal(_bits(q0), _bits(q1)) and torch.equal(s0.view(-1), s1.view(-1))


@pytest.mark.parametrize("fp8_attn", [False, True])
@pytest.mark.parametrize("t", TS)
def test_attached_copy(t: int, fp8_attn: bool) -> None:
    attn, gate = _inputs(t, fp8_attn)
    inplace = not fp8_attn
    y_ref = ew.fused_sigmoid_mul(attn.clone(), gate, inplace=inplace)
    q_ref, s_ref = per_token_group_quant_fp8(y_ref, group_size=HID)
    with ew.per_token_fp8_gate_output():
        y = ew.fused_sigmoid_mul(attn.clone(), gate, inplace=inplace)
    if not is_gfx1250_supported():  # there only the FP8 copy is written
        assert torch.equal(y, y_ref)
    fp8 = ew.take_per_token_fp8(y)
    assert fp8 is not None
    assert torch.equal(_bits(fp8[0]), _bits(q_ref))
    assert torch.equal(fp8[1].view(-1), s_ref.view(-1))
    assert ew.take_per_token_fp8(y) is None  # taken once


def test_inplace_call_outside_the_request_clears_a_stale_copy() -> None:
    attn, gate = _inputs(8, False)
    with ew.per_token_fp8_gate_output():
        y = ew.fused_sigmoid_mul(attn, gate, inplace=True)
    assert y is attn
    ew.fused_sigmoid_mul(attn, gate, inplace=True)
    assert ew.take_per_token_fp8(attn) is None


@pytest.mark.skipif(not is_gfx1250_supported(), reason="gfx1250 writes only the copy")
@pytest.mark.parametrize("t", [4, 680])
def test_gfx1250_leaves_the_attention_output_alone(t: int) -> None:
    attn, gate = _inputs(t, False)
    before = attn.clone()
    with ew.per_token_fp8_gate_output():
        y = ew.fused_sigmoid_mul(attn, gate.reshape(t, HID), inplace=True)
    assert y is attn and torch.equal(attn, before)
    q, s = ew.take_per_token_fp8(y)
    q_ref, s_ref = ew.fused_sigmoid_mul(before, gate, quant=True)
    assert torch.equal(_bits(q), _bits(q_ref)) and torch.equal(s, s_ref)


@pytest.mark.skipif(not is_gfx1250_supported(), reason="two-tile kernel of gfx1250")
@pytest.mark.parametrize("fp8_attn", [False, True])
@pytest.mark.parametrize("t", [1, 48, 680, 3001])
def test_gfx1250_flat_gate_takes_two_tiles(t: int, fp8_attn: bool) -> None:
    """A gate with contiguous rows, as a flat tensor and as [T, heads, head_dim] in a
    wider buffer, against the strided gate, which keeps the one-tile kernel."""
    attn, strided = _inputs(t, fp8_attn)
    wide = torch.zeros(t, HID + 1024, dtype=torch.bfloat16, device="cuda")
    wide[:, 1024:] = strided.reshape(t, HID)
    kernel = ew._sigmoid_gate_quant_kernel
    results = []
    for gate, taken in (
        (strided, 0),
        (strided.reshape(t, HID), 1),
        (wide[:, 1024:].view(t, HEADS, DIM), 1),
    ):
        with patch.object(ew, "_sigmoid_gate_quant_kernel", wraps=kernel) as spy:
            spy.__getitem__.side_effect = kernel.__getitem__
            results.append(ew.fused_sigmoid_mul(attn, gate, quant=True))
        assert spy.__getitem__.call_count == taken
    for q, s in results[1:]:
        assert torch.equal(_bits(q), _bits(results[0][0]))
        assert torch.equal(s, results[0][1])


@pytest.mark.parametrize("real_tokens", [5, 8])
def test_padded_extend_keeps_the_gate(real_tokens: int) -> None:
    """RadixAttention pads the output of a padded extend into another tensor, so o_proj
    gets that tensor and not the attached copy: it has to hold the gated output."""
    rows = 8
    attn, gate = _inputs(rows, False)
    expected = ew.fused_sigmoid_mul(attn.clone(), gate, inplace=True)

    class Backend:
        plans_padded_extend_rows = False

        def forward(self, q, k, v, layer, forward_batch, save_kv_cache, *, output_gate):
            out = forward_batch._attn_output
            out = (
                attn.clone() if out is None else out.view(-1, HID).copy_(attn[: len(q)])
            )
            return ew.fused_sigmoid_mul(out, output_gate, inplace=True)

    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        global_num_token_non_padded_cpu=real_tokens,
        out_cache_loc=torch.arange(rows, device="cuda"),
        positions=torch.arange(rows, device="cuda"),
        mha_return_lse=False,
        _attn_output=None,
    )
    layer = SimpleNamespace(
        qk_head_dim=DIM, v_head_dim=DIM, tp_q_head_num=HEADS, is_cross_attention=False
    )
    q = attn.view(rows, HEADS, DIM)
    with (
        patch.object(graph_utils, "get_attn_backend", return_value=Backend()),
        patch.object(qwen4_exp, "per_token_fp8_linear_applies", return_value=True),
    ):
        takes_copy = qwen4_exp._takes_fp8_gate_output(
            None, num_tokens=rows, forward_batch=batch
        )
        with ew.per_token_fp8_gate_output() if takes_copy else nullcontext():
            if real_tokens < rows:
                out = graph_utils._attention_on_real_rows(
                    layer, real_tokens, q, q, q, batch, True, output_gate=gate
                )
            else:
                out = Backend().forward(q, q, q, layer, batch, True, output_gate=gate)
    fp8 = ew.take_per_token_fp8(out)
    if fp8 is None:
        out = out.view(rows, HID)
        assert torch.equal(out[:real_tokens], expected[:real_tokens])
        assert not out[real_tokens:].any()
    assert (fp8 is not None) == (real_tokens == rows)
