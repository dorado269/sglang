"""gfx1250's prefill HC path: the mix with the inject partials in its up kernel, the
combine (and next norm) from those partials, and where GatedResidual takes them."""

import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise import hc_triton
from sglang.kernels.ops.gemm import hc_mix_opt
from sglang.srt.layers import hyperconnection
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

try:
    from sglang.kernels.ops.gemm import hc_mix_gluon
except ImportError:  # Triton without Gluon for gfx1250
    hc_mix_gluon = None

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(
    hc_mix_gluon is None
    or not (torch.cuda.is_available() and is_hip() and is_gfx1250_supported()),
    reason="the kernels are gfx1250 only",
)

HC, HS, R, EPS = 4, 2560, 320, 1e-6
# The first row count of the path, a partial row block, and both sides of the row
# counts where the combine's grid and the up kernel change.
ROWS = [385, 1000, 2048, 2999, 3000, 3001]


def _bf16(*shape, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(torch.bfloat16)


def _weights(hs=HS, r=R, hc=HC):
    k = hc * hs
    return _bf16(r, k, scale=0.01), _bf16(k, r, scale=0.05), _bf16(hc, k, scale=0.02)


def _mix_reference(x, w_down, w_up, hc=HC, dtype=torch.float64):
    """The mix in ``dtype``; BF16 is the same math as separate torch ops."""
    x, w_down, w_up = (t.to(dtype) for t in (x, w_down, w_up))
    gate = torch.sigmoid(F.linear(F.silu(F.linear(x, w_down) / hc), w_up))
    return (gate * x).unflatten(-1, (hc, -1)).mean(-2)


def _combine_reference(block, residual, dots, norm_weight):
    """FP64, with the combine's result rounded to BF16 before the norm."""
    hc = dots.shape[-1]
    gate = 2 * torch.sigmoid(dots.double() / hc)
    streams = residual.double().unflatten(-1, (hc, -1))
    combined = streams + gate[..., None] * block.double()[:, None]
    x = combined.to(torch.bfloat16).double()
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    normed = normed * (1 + norm_weight.double().view(hc, -1))
    return combined.flatten(1), normed.flatten(1)


def _error(got, reference):
    return float((got.double() - reference).norm() / reference.norm())


def _assert_bf16_close(got, reference, ulps=1):
    # atol: FP32 sums that cancel.
    torch.testing.assert_close(got.double(), reference, rtol=ulps * 8e-3, atol=1e-4)


def _same(got, want):
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("rows", ROWS)
def test_mix_matches_reference(rows):
    torch.manual_seed(rows)
    w_down, w_up, inject = _weights()
    x = _bf16(rows, HC * HS)
    reference = _mix_reference(x, w_down, w_up)
    torch_error = _error(
        _mix_reference(x, w_down, w_up, dtype=torch.bfloat16), reference
    )
    with patch.object(
        hc_mix_gluon, "launch_up_prefill", wraps=hc_mix_gluon.launch_up_prefill
    ) as gluon:
        out, parts = hc_triton.hc_mix_prefill_gfx1250(x, w_down, w_up, HC, HS, inject)
        plain, no_parts = hc_triton.hc_mix_prefill_gfx1250(x, w_down, w_up, HC, HS)
    assert gluon.call_count == (2 if rows >= 3000 else 0)
    assert no_parts is None
    _same(plain, out)
    assert _error(out, reference) < 1.1 * torch_error
    dots = x.double() @ inject.double().T
    torch.testing.assert_close(parts.sum(0).double(), dots, rtol=1e-4, atol=1e-4)
    with patch.object(hc_triton, "_GLUON_UP_MIN_ROWS", rows + 1):
        triton_out, triton_parts = hc_triton.hc_mix_prefill_gfx1250(
            x, w_down, w_up, HC, HS, inject
        )
    _assert_bf16_close(out, triton_out.double())
    _same(parts, triton_parts)


# The rank sets how many weight tiles a program of the Gluon kernel holds: 2, 3 and 4.
@pytest.mark.parametrize("r", [128, 192, 256])
def test_gluon_mix_at_other_ranks(r):
    torch.manual_seed(r)
    w_down, w_up, inject = _weights(r=r)
    x = _bf16(3001, HC * HS)
    assert hc_mix_gluon.up_prefill_supported(x, w_up, HC)
    out, parts = hc_triton.hc_mix_prefill_gfx1250(x, w_down, w_up, HC, HS, inject)
    with patch.object(hc_triton, "_GLUON_UP_MIN_ROWS", 3002):
        triton_out, triton_parts = hc_triton.hc_mix_prefill_gfx1250(
            x, w_down, w_up, HC, HS, inject
        )
    _assert_bf16_close(out, triton_out.double())
    _same(parts, triton_parts)


@pytest.mark.parametrize("rows", [1000, 3001])
def test_padding_rows_do_not_reach_the_others(rows):
    """A prefill graph's rows past the prompt hold anything, NaN included."""
    torch.manual_seed(rows)
    w_down, w_up, inject = _weights()
    x, block, residual = (_bf16(rows, n) for n in (HC * HS, HS, HC * HS))
    weight = _bf16(HC * HS, scale=0.1)
    real = rows - 13

    def run():
        mixed, parts = hc_triton.hc_mix_prefill_gfx1250(x, w_down, w_up, HC, HS, inject)
        outs = hc_triton.hc_combine_parts(block, residual, parts, HC, HS, weight, EPS)
        return [t[:real] for t in (mixed, *outs)]

    want = run()
    for t in (x, block, residual):
        t[real:] = float("nan")
    for got, ref in zip(run(), want):
        _same(got, ref)


@pytest.mark.parametrize("rows", [385, 2048, 3001])
def test_scale_in_the_down_gemm_is_exact(rows):
    """1 / hc as the GEMM's alpha gives the bits of scaling its result, and beta=0
    does not read the first operand."""
    torch.manual_seed(rows)
    w_down, _, _ = _weights()
    x = _bf16(rows, HC * HS)
    nan = torch.full((), float("nan"), device="cuda", dtype=x.dtype)
    got = torch.addmm(nan, x, w_down.t(), beta=0, alpha=1.0 / HC)
    _same(got, F.linear(x, w_down).mul_(1.0 / HC))


def test_misaligned_input_takes_the_triton_up_kernel():
    """The Gluon kernel's copies need 16-byte bases."""
    torch.manual_seed(0)
    rows = 3001
    w_down, w_up, inject = _weights()
    x = _bf16(rows * HC * HS + 8)[1:-7].view(rows, HC * HS)
    assert x.data_ptr() % 16 != 0
    assert not hc_mix_gluon.up_prefill_supported(x, w_up, HC)
    assert hc_mix_gluon.up_prefill_supported(x.clone(), w_up, HC)
    out, parts = hc_triton.hc_mix_prefill_gfx1250(x, w_down, w_up, HC, HS, inject)
    want, want_parts = hc_triton.hc_mix_prefill_gfx1250(
        x.clone(), w_down, w_up, HC, HS, inject
    )
    _assert_bf16_close(out, want.double())
    _same(parts, want_parts)


# 2048: one tile per branch row instead of 2048 + 512. 1536: 24 column blocks.
@pytest.mark.parametrize("hs", [HS, 2048, 1536])
@pytest.mark.parametrize("rows", [1, 7, 385, 2999, 3000])
def test_combine_matches_reference(rows, hs):
    torch.manual_seed(rows)
    block, residual = _bf16(rows, hs), _bf16(rows, HC * hs, scale=3)
    parts = torch.randn(hs // 64, rows, HC, device="cuda") * 0.5
    weight = _bf16(HC * hs, scale=0.1)
    args = (block, residual, parts, HC, hs)
    assert hc_triton.hc_combine_parts_supported(*args)
    ref_combined, ref_normed = _combine_reference(block, residual, parts.sum(0), weight)
    combined, normed = hc_triton.hc_combine_parts(*args, weight, EPS)
    _assert_bf16_close(combined, ref_combined)
    # Two: the combined value it normalizes may round the other way.
    _assert_bf16_close(normed, ref_normed, ulps=2)
    only_combined, none = hc_triton.hc_combine_parts(*args)
    assert none is None
    _assert_bf16_close(only_combined, ref_combined)
    # One program per row block gives the bits of one per row block and branch.
    with patch.object(hc_triton, "_COMBINE_BRANCH_MAX_ROWS", 0):
        by_block = hc_triton.hc_combine_parts(*args, weight, EPS)
    _same(by_block[0], combined)
    _same(by_block[1], normed)


def _layer(hs=HS, r=R, hc=HC, use_combine=True):
    config = HyperConnectionConfig(
        hc_count=hc, hidden_size=hs, hc_lowrank=r, hc_per_branch_norm=True
    )
    layer = GatedResidual(config, use_combine=use_combine).cuda().bfloat16()
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(torch.randn_like(p) * 0.02)
    return layer.requires_grad_(False)


def _check_layer(layer, rows, normalize):
    """One sublayer as its callers run it: ``mix``, then ``combine`` (DFlash) or
    ``combine_and_normalize`` (Qwen), against FP64."""
    hs, hc = layer.hidden_size, layer.hc_count
    streams, block = _bf16(rows, hc * hs), _bf16(rows, hs)
    mixed, residuals = layer.mix(streams)
    normed = residuals[1]
    down, up = layer.input_mix_weight_down.weight, layer.input_mix_weight_up.weight
    reference = _mix_reference(normed, down, up, hc)
    plain = _mix_reference(normed, down, up, hc, torch.bfloat16)
    assert _error(mixed, reference) < 1.1 * _error(plain, reference)
    dots = normed.double() @ layer.block_inject_weight.weight.double().T
    ref_combined, ref_normed = _combine_reference(
        block, streams, dots, layer.hc_norm.weight
    )
    if normalize:
        combined, prepared = layer.combine_and_normalize(
            block, residuals, layer.hc_norm
        )
        _assert_bf16_close(prepared, ref_normed, ulps=2)
    else:
        combined = layer.combine(block, residuals)
    _assert_bf16_close(combined, ref_combined)
    return residuals


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("rows", [385, 2047, 2048, 3001])
@pytest.mark.parametrize("hs, r, hc", [(HS, R, HC), (512, 64, 4), (1024, 128, 2)])
def test_gated_residual(hs, r, hc, rows, normalize):
    torch.manual_seed(rows)
    residuals = _check_layer(_layer(hs, r, hc), rows, normalize)
    assert isinstance(residuals[2], hyperconnection._PrefillInject)


def test_gated_residual_starts_where_hc_mix_opt_ends():
    torch.manual_seed(0)
    layer, mixer = _layer(), _layer(use_combine=False)
    last = hc_mix_opt.MAX_ROWS
    with patch.object(
        hyperconnection,
        "hc_mix_prefill_gfx1250",
        wraps=hyperconnection.hc_mix_prefill_gfx1250,
    ) as prefill:
        _, (_, _, partials) = layer.mix(_bf16(last, HC * HS))
        assert isinstance(partials, hyperconnection._InjectLogits)
        mixer.mix(_bf16(last, HC * HS))
        prefill.assert_not_called()
        _, (_, _, partials) = layer.mix(_bf16(last + 1, HC * HS))
        assert isinstance(partials, hyperconnection._PrefillInject)
        assert mixer.mix(_bf16(last + 1, HC * HS))[1][2] is None
        assert prefill.call_count == 2


@pytest.mark.parametrize("reason", ["architecture", "batch invariant"])
def test_gated_residual_elsewhere_keeps_the_2048_row_limit(reason):
    layer = _layer()
    name, value = {
        "architecture": ("hc_mix_prefill_gfx1250_supported", False),
        "batch invariant": ("is_batch_invariant_mode_enabled", True),
    }[reason]
    with (
        patch.object(hyperconnection, name, return_value=value),
        patch.object(
            hyperconnection, "hc_mix_prefill", wraps=hyperconnection.hc_mix_prefill
        ) as prefill,
    ):
        assert layer.mix(_bf16(2047, HC * HS))[1][2] is None
        prefill.assert_not_called()
        assert layer.mix(_bf16(2048, HC * HS))[1][2] is None
        prefill.assert_called_once()


def test_combine_falls_back():
    """An FP32 block output is combined from the normed residual, and a next norm with
    fewer weights than the streams is left to the next mix."""
    torch.manual_seed(0)
    rows = 385
    layer = _layer()
    streams, block = _bf16(rows, HC * HS), _bf16(rows, HS)
    _, residuals = layer.mix(streams)
    want = layer.combine(block, residuals)
    combined, prepared = layer.combine_and_normalize(
        block.float(), residuals, layer.hc_norm
    )
    assert prepared is None and combined.dtype == torch.bfloat16
    # That path rounds the inject dots to BF16.
    torch.testing.assert_close(combined, want, rtol=2e-2, atol=2e-2)
    short = hyperconnection.GroupedGemmaRMSNorm(2 * HS, group_size=HS).cuda()
    combined, prepared = layer.combine_and_normalize(block, residuals, short)
    assert prepared is None
    _same(combined, want)


def test_attention_tp_row_slices():
    """Attention-TP scatter gives each rank rows of the residual and of the partials;
    a rank's combine must give those rows of the full one."""
    torch.manual_seed(0)
    rows = 1000
    layer = _layer()
    block = _bf16(rows, HS)
    _, residuals = layer.mix(_bf16(rows, HC * HS))
    full = layer.combine_and_normalize(block, residuals, layer.hc_norm)
    slices = zip(block.tensor_split(3), *(t.tensor_split(3) for t in residuals))
    for rank, (rank_block, *rank_residuals) in enumerate(slices):
        assert not rank_residuals[2].parts.is_contiguous()
        got = layer.combine_and_normalize(
            rank_block, tuple(rank_residuals), layer.hc_norm
        )
        _same(got[0], full[0].tensor_split(3)[rank])
        _same(got[1], full[1].tensor_split(3)[rank])


@pytest.mark.parametrize("rows", [385, 3001])
def test_graph_replay_matches_eager(rows):
    torch.manual_seed(rows)
    layer = _layer()
    streams, block = _bf16(rows, HC * HS), _bf16(rows, HS)

    def run():
        mixed, residuals = layer.mix(streams)
        return (
            mixed,
            *layer.combine_and_normalize(block, residuals, layer.hc_norm),
        )

    run()  # compiles the kernels
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = run()
    streams.copy_(_bf16(rows, HC * HS))
    block.copy_(_bf16(rows, HS))
    graph.replay()
    for got, want in zip(outs, run()):
        _same(got, want)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
