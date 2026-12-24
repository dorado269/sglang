import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm import hc_mix_opt, hc_mix_twopass
from sglang.kernels.ops.gemm.hc_mix_opt_prefill import (
    hc_mix_opt_prefill,
    hc_mix_opt_prefill_min_rows,
    hc_mix_opt_prefill_supported,
)
from sglang.srt.layers import hyperconnection
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_hip() and is_gfx1250_supported()),
    reason="hc_mix_opt_prefill's kernels are gfx1250 only",
)

HC, HS, R, EPS = 4, 2560, 320, 1e-6
K = HC * HS
# Both sides of every tile size, full and partial row blocks.
ROWS = [1, 7, 97, 256, 320, 321, 512, 513, 768, 769, 1024, 1025, 2048, 2049]
ROWS += [3001, 4096, 4097, 5000]


def _bf16(*shape, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(torch.bfloat16)


def _layer(hs=HS, r=R, hc=HC):
    k = hc * hs
    return (
        _bf16(r, k, scale=0.02),
        _bf16(k, r, scale=0.05),
        _bf16(k, scale=0.1),
        _bf16(hc, k, scale=0.02),
    )


def _pending(rows, hs=HS, hc=HC):
    logits = torch.randn(rows, hc, device="cuda") * 3
    return _bf16(rows, hc * hs), _bf16(rows, hs), logits


def _reference(x, w_down, w_up, w_norm, w_inject):
    """FP64, rounded to BF16 where the kernels round."""
    hc = w_inject.shape[0]
    hs = x.shape[1] // hc
    x = x.double()
    rstd = torch.rsqrt(x.unflatten(-1, (hc, hs)).pow(2).mean(-1) + EPS)
    rstd = rstd.repeat_interleave(hs, dim=1)
    scaled = (x * (1 + w_norm.double())).to(torch.bfloat16).double() * rstd
    normed = x * rstd * (1 + w_norm.double())
    t = F.silu(scaled @ w_down.double().T / hc).to(torch.bfloat16).double()
    gate = torch.sigmoid(t @ w_up.double().T)
    mixed = (gate * normed).unflatten(-1, (hc, hs)).mean(-2)
    return mixed, scaled @ w_inject.double().T


def _error(got, reference):
    return float((got.double() - reference).norm() / reference.norm())


def _exact(x, w_down, w_up, w_norm, w_inject, dtype=torch.float64):
    """Norm, mix and inject dots in ``dtype``; BF16 is separate torch ops rounding each
    result, as the path of the other GPUs."""
    hc = w_inject.shape[0]
    streams = x.double().unflatten(-1, (hc, -1))
    rstd = torch.rsqrt(streams.pow(2).mean(-1, keepdim=True) + EPS)
    normed = ((streams * rstd).flatten(1) * (1 + w_norm.double())).to(dtype)
    w_down, w_up, w_inject = (t.to(dtype) for t in (w_down, w_up, w_inject))
    gate = torch.sigmoid(F.linear(F.silu(F.linear(normed, w_down) / hc), w_up))
    mixed = (gate * normed).unflatten(-1, (hc, -1)).mean(-2)
    return mixed, normed.double() @ w_inject.double().T


def _exact_combine(h, y, g):
    hc = g.shape[1]
    gate = 2 * torch.sigmoid(g.double() / hc)
    streams = h.double().unflatten(-1, (hc, -1))
    return (streams + gate[..., None] * y.double()[:, None]).flatten(1)


def _check(rows, hs, r=R, hc=HC):
    torch.manual_seed(rows)
    w_down, w_up, w_norm, w_inject = _layer(hs, r, hc)
    h, y, g = _pending(rows, hs, hc)
    assert hc_mix_opt_prefill_supported(h, w_down, w_up, w_norm, hc, hs, w_inject)

    def mix(x, inject, pending=None):
        return hc_mix_opt_prefill(x, w_down, w_up, w_norm, hc, hs, EPS, inject, pending)

    # Guard rows behind the output catch a store past the last row.
    buf = torch.full((rows + 300, hc * hs), 7.0, dtype=torch.bfloat16, device="cuda")
    x = buf[:rows]
    mixed, logits = mix(x, w_inject, (h, y, g))
    assert (buf[rows:] == 7).all()
    torch.testing.assert_close(
        x.double(), _exact_combine(h, y, g), rtol=8e-3, atol=1e-4
    )
    weights = (w_down, w_up, w_norm, w_inject)
    exact, exact_logits = _exact(x, *weights)
    plain, plain_logits = _exact(x, *weights, dtype=torch.bfloat16)
    assert _error(mixed, exact) < 1.1 * _error(plain, exact)
    if rows >= 385:  # few rows have too few logits for a mean error
        assert _error(logits, exact_logits) < 1.1 * _error(plain_logits, exact_logits)
    ref_mixed, ref_logits = _reference(x, w_down, w_up, w_norm, w_inject)
    torch.testing.assert_close(mixed.double(), ref_mixed, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(logits.double(), ref_logits, rtol=1e-3, atol=1e-3)
    # The same residual without a pending combine, with and without inject logits: other
    # specializations, whose FP32 contractions may round a BF16 result the other way.
    before = x.clone()
    for inject in (w_inject, None):
        mixed2, logits2 = mix(x, inject)
        torch.testing.assert_close(mixed2, mixed, rtol=8e-3, atol=1e-4)
        if inject is None:
            assert logits2 is None
        else:
            torch.testing.assert_close(logits2, logits, rtol=1e-4, atol=1e-4)
    assert torch.equal(x, before)


@pytest.mark.parametrize("rows", ROWS)
def test_matches_reference(rows):
    _check(rows, HS)


@pytest.mark.parametrize("rows", [385, 3000])
@pytest.mark.parametrize(
    "hs, r, hc",
    [
        (2048, 320, 4),
        (1536, 128, 4),
        (512, 64, 4),
        (1024, 128, 2),
        (HS, 192, 4),
        (HS, 256, 4),
        # Above rank 320 with narrower K chunks.
        (HS, 384, 4),
        (2048, 512, 4),
    ],
)
def test_other_shapes(hs, r, hc, rows):
    _check(rows, hs, r, hc)


@pytest.mark.parametrize("rows", [1000, 3001, 5000])
def test_padding_rows_do_not_reach_the_others(rows):
    """A prefill graph's rows past the prompt hold anything, NaN included."""
    torch.manual_seed(rows)
    w_down, w_up, w_norm, w_inject = _layer()
    pending = _pending(rows)
    real = rows - 13

    def run():
        x = torch.empty_like(pending[0])
        outs = hc_mix_opt_prefill(
            x, w_down, w_up, w_norm, HC, HS, EPS, w_inject, pending
        )
        return [t[:real] for t in (x, *outs)]

    want = run()
    for t in pending:
        t[real:] = float("nan")
    for got, ref in zip(run(), want):
        assert torch.equal(got, ref)


def test_layer_imports_without_the_gfx1250_backend():
    """Every platform imports the layer; its Triton may lack Gluon for gfx1250."""
    code = (
        "import sys; sys.modules['triton.experimental.gluon'] = None; "
        "import sglang.srt.layers.hyperconnection"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_declines_operands_the_data_mover_cannot_read():
    w_down, w_up, w_norm, w_inject = _layer()
    h, y, g = _pending(400)
    shifted = _bf16(400 * K + 8)[1:-7].view(400, K)
    assert shifted.data_ptr() % 16 != 0
    args = (w_down, w_up, w_norm, HC, HS, w_inject)
    assert hc_mix_opt_prefill_supported(h, *args, pending=(h, y, g))
    assert not hc_mix_opt_prefill_supported(shifted, *args)
    assert not hc_mix_opt_prefill_supported(h, *args, pending=(shifted, y, g))
    norm = _bf16(K + 1)[1:]
    assert not hc_mix_opt_prefill_supported(h, w_down, w_up, norm, *args[3:])
    inject = _bf16(HC * K + 1)[1:].view(HC, K)
    assert not hc_mix_opt_prefill_supported(h, *args[:-1], inject)


def test_graphs_with_changing_rows_repeat_bitwise():
    """Chains of different row counts, captured in graphs and replayed in turn, repeat the
    bits of their first run."""
    torch.manual_seed(0)
    layers = [_layer() for _ in range(3)]

    def chain(x):
        pending, outs = None, []
        for w_down, w_up, w_norm, w_inject in layers:
            mixed, logits = hc_mix_opt_prefill(
                x, w_down, w_up, w_norm, HC, HS, EPS, w_inject, pending
            )
            outs += [mixed, logits]
            pending = (x, mixed, logits)
            x = torch.empty_like(x)
        return outs

    wrong = torch.zeros((), dtype=torch.int64, device="cuda")
    graphs = []
    for rows in ROWS:
        x = _bf16(rows, K)
        first = [t.clone() for t in chain(x)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for t, f in zip(chain(x), first):
                wrong += (t != f).any()
        graphs.append((graph, x, first))  # a graph does not keep its inputs alive
    for i in range(500):
        graphs[i * 7 % len(graphs)][0].replay()
    torch.cuda.synchronize()
    assert wrong.item() == 0


def _gated_residual(hs=HS, r=R, hc=HC, use_combine=True):
    config = HyperConnectionConfig(
        hc_count=hc, hidden_size=hs, hc_lowrank=r, hc_per_branch_norm=True
    )
    layer = GatedResidual(config, use_combine=use_combine).cuda().bfloat16()
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(torch.randn_like(p) * 0.02)
    return layer.requires_grad_(False)


def _layer_weights(layer):
    return (
        layer.input_mix_weight_down.weight,
        layer.input_mix_weight_up.weight,
        layer.hc_norm.weight,
        layer.block_inject_weight.weight,
    )


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("rows", [100, 385, 2047, 2048, 3001])
@pytest.mark.parametrize("hs, r, hc", [(HS, R, HC), (512, 64, 4), (1024, 128, 2)])
def test_gated_residual(hs, r, hc, rows, deferred):
    """Two sublayers as their callers run them, against FP64: ``combine`` right away
    (DFlash), or handed to the next mix (Qwen)."""
    torch.manual_seed(rows)
    first, second = (_gated_residual(hs, r, hc) for _ in range(2))
    streams, block = _bf16(rows, hc * hs), _bf16(rows, hs)
    mixed, residuals = first.mix(streams)
    assert isinstance(residuals[2], hyperconnection._InjectLogits)
    exact, logits = _exact(streams, *_layer_weights(first))
    plain, _ = _exact(streams, *_layer_weights(first), dtype=torch.bfloat16)
    assert _error(mixed, exact) < 1.1 * _error(plain, exact)
    if deferred:
        combined, prepared = first.combine_and_normalize(
            block, residuals, second.hc_norm
        )
        assert isinstance(prepared, hyperconnection._PendingInject)
    else:
        combined, prepared = first.combine(block, residuals), None
    mixed, _ = second.mix(combined, prepared_norm=prepared)
    # The gate comes from logits with the norm's BF16 rounding in them.
    torch.testing.assert_close(
        combined.double(), _exact_combine(streams, block, logits), rtol=2e-2, atol=2e-2
    )
    exact, _ = _exact(combined, *_layer_weights(second))
    plain, _ = _exact(combined, *_layer_weights(second), dtype=torch.bfloat16)
    assert _error(mixed, exact) < 1.1 * _error(plain, exact)


@pytest.mark.parametrize("hs, r", [(HS, R), (HS, 256), (512, 64)])
def test_gated_residual_starts_at_the_row_limit(hs, r):
    torch.manual_seed(0)
    layer, mixer = (_gated_residual(hs, r, use_combine=c) for c in (True, False))
    k = HC * hs
    limit = hc_mix_opt_prefill_min_rows(r, k)
    with patch.object(
        hyperconnection, "hc_mix_opt_prefill", wraps=hc_mix_opt_prefill
    ) as prefill:
        layer.mix(_bf16(limit - 1, k))
        mixer.mix(_bf16(limit - 1, k))
        prefill.assert_not_called()
        layer.mix(_bf16(limit, k))
        assert mixer.mix(_bf16(limit, k))[1][2] is None
        assert prefill.call_count == 2


def test_hc_mix_opt_takes_over_where_the_prefill_mix_is_off():
    layer = _gated_residual()
    with (
        hyperconnection.envs.SGLANG_HIP_HC_MIX_PREFILL.override(False),
        patch.object(hyperconnection, "hc_mix_opt_prefill") as prefill,
    ):
        _, residuals = layer.mix(_bf16(hc_mix_opt.MAX_ROWS, K))
        prefill.assert_not_called()
    assert isinstance(residuals[2], hyperconnection._InjectLogits)


@pytest.mark.parametrize("reason", ["declined", "batch invariant"])
def test_gated_residual_elsewhere_keeps_the_2048_row_limit(reason):
    layer = _gated_residual()
    name, value = {
        "declined": ("hc_mix_opt_prefill_supported", False),
        "batch invariant": ("is_batch_invariant_mode_enabled", True),
    }[reason]
    with (
        patch.object(hyperconnection, name, return_value=value),
        patch.object(
            hyperconnection, "hc_mix_prefill", wraps=hyperconnection.hc_mix_prefill
        ) as prefill,
    ):
        assert layer.mix(_bf16(2047, K))[1][2] is None
        prefill.assert_not_called()
        assert layer.mix(_bf16(2048, K))[1][2] is None
        prefill.assert_called_once()


@pytest.mark.parametrize("hs", [HS, 1536, 512])
@pytest.mark.parametrize("rows", [1, 7, 256, 257, 2048, 4101])
def test_combine_that_is_not_deferred(rows, hs):
    """The combine before a PLE layer, which no mix takes over: the same bits whatever
    rows and columns a program holds, and nothing behind the last row."""
    torch.manual_seed(rows)
    h, y, g = _pending(rows, hs)
    out = hc_mix_twopass.hc_apply_inject(h, y, g, HC)
    torch.testing.assert_close(
        out.double(), _exact_combine(h, y, g), rtol=8e-3, atol=1e-4
    )
    guarded = torch.full((rows + 40, HC * hs), 7.0, dtype=h.dtype, device="cuda")
    for tile in ((1, 1024), (16, 256)):
        with (
            patch.object(hc_mix_twopass, "_inject_tile", return_value=tile),
            patch.object(hc_mix_twopass.torch, "empty_like", return_value=guarded),
        ):
            hc_mix_twopass.hc_apply_inject(h, y, g, HC)
        assert torch.equal(guarded[:rows], out)
        assert (guarded[rows:] == 7).all()


@pytest.mark.parametrize("rows", [385, 2048])
def test_switch_turns_the_prefill_mix_off(rows):
    layer = _gated_residual()
    streams = _bf16(rows, K)
    want = layer.mix(streams)[0]
    with (
        hyperconnection.envs.SGLANG_HIP_HC_MIX_PREFILL.override(False),
        patch.object(hyperconnection, "hc_mix_opt_prefill") as prefill,
        patch.object(hyperconnection, "hc_mix_prefill") as blas,
    ):
        mixed, residuals = layer.mix(streams)
        prefill.assert_not_called()
        blas.assert_not_called()
    assert residuals[2] is None
    torch.testing.assert_close(mixed, want, rtol=3e-2, atol=3e-3)


def test_declines_without_the_gfx1250_backend():
    """A Triton without that Gluon backend: other mixes serve both row ranges."""
    backend = "triton.experimental.gluon.language.amd.cdna5"
    layer = _gated_residual()
    available = hc_mix_opt.gfx1250_gluon_available
    streams = {rows: _bf16(rows, K) for rows in (32, 200, 400)}
    want = {rows: layer.mix(x)[0] for rows, x in streams.items()}
    available.cache_clear()
    try:
        with patch.dict(sys.modules, {backend: None}):
            args = (*_layer_weights(layer)[:3], HC, HS)
            assert not hc_mix_opt.hc_mix_opt_supported(streams[32], *args)
            assert not hc_mix_opt_prefill_supported(streams[400], *args)
            for rows, x in streams.items():
                mixed, _ = layer.mix(x)
                torch.testing.assert_close(mixed, want[rows], rtol=3e-2, atol=3e-3)
    finally:
        available.cache_clear()
    assert available()


@pytest.mark.parametrize("operand", ["fp32 block output", "misaligned block output"])
def test_deferred_combine_that_does_not_fit_is_applied_first(operand):
    torch.manual_seed(0)
    rows = 385
    first, second = _gated_residual(), _gated_residual()
    block = _bf16(rows, HS)
    _, residuals = first.mix(_bf16(rows, K))
    streams, prepared = first.combine_and_normalize(block, residuals, second.hc_norm)
    want = second.mix(streams, prepared_norm=prepared)[0]
    if operand == "fp32 block output":
        other = block.float()
    else:
        other = torch.empty(rows * HS + 1, dtype=block.dtype, device="cuda")[1:]
        other = other.view(rows, HS).copy_(block)
        assert other.data_ptr() % 16 != 0
    other_streams, prepared = first.combine_and_normalize(
        other, residuals, second.hc_norm
    )
    got = second.mix(other_streams, prepared_norm=prepared)[0]
    torch.testing.assert_close(other_streams, streams, rtol=8e-3, atol=1e-4)
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)


def test_attention_tp_row_slices():
    """Attention-TP scatter gives each rank rows of the residual and of the logits; a
    rank's combine and next mix must give those rows of the full one."""
    torch.manual_seed(0)
    rows = 3 * 512
    first, second = _gated_residual(), _gated_residual()
    block = _bf16(rows, HS)
    _, residuals = first.mix(_bf16(rows, K))

    def step(block, residuals):
        streams, prepared = first.combine_and_normalize(
            block, residuals, second.hc_norm
        )
        return second.mix(streams, prepared_norm=prepared)[0], streams

    full = step(block, residuals)
    slices = zip(block.tensor_split(3), *(t.tensor_split(3) for t in residuals))
    for rank, (rank_block, *rank_residuals) in enumerate(slices):
        got = step(rank_block, tuple(rank_residuals))
        for a, b in zip(got, full):
            # Another row count takes other tiles, which round FP32 sums differently.
            torch.testing.assert_close(a, b.tensor_split(3)[rank], rtol=8e-3, atol=1e-4)


def test_padded_prefill_bucket_in_a_breakable_graph():
    """Qwen4's prefill call: layers built under the model's default dtype, a padded
    bucket, the sublayers as eager breaks, the terminal mixer last."""
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        eager_on_graph,
    )
    from sglang.srt.model_loader.utils import set_default_torch_dtype

    bucket = 16384
    config = hyperconnection.HyperConnectionConfig(
        hc_count=HC,
        hidden_size=HS,
        params_dtype=torch.bfloat16,
        hc_lowrank=R,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        attn, mlp = (hyperconnection.GatedResidual(config) for _ in range(2))
        mixer = hyperconnection.GatedResidual(config, use_combine=False)
    torch.manual_seed(0)
    for layer in (attn, mlp, mixer):
        w_down, w_up, w_norm, w_inject = _layer()
        layer.input_mix_weight_down.weight.data.copy_(w_down)
        layer.input_mix_weight_up.weight.data.copy_(w_up)
        # The checkpoint's norm goes through the parameter's own loader.
        layer.hc_norm.weight.weight_loader(layer.hc_norm.weight, w_norm.float())
        if layer.block_inject_weight is not None:
            layer.block_inject_weight.weight.data.copy_(w_inject)
    real = [bucket]

    @eager_on_graph
    def sublayer(hidden_states, output):
        n = real[0]
        output[:n].copy_(hidden_states[:n].flip(1))
        output[n:].zero_()

    embeds = torch.empty((bucket, HS), dtype=torch.bfloat16, device="cuda")
    taken = []

    def forward():
        streams, prepared = torch.cat([embeds] * HC, dim=-1), None
        for layer, after in ((attn, mlp), (mlp, mixer)):
            hidden_states, residuals = layer.mix(streams, prepared_norm=prepared)
            output = torch.empty_like(hidden_states)
            sublayer(hidden_states, output)
            streams, prepared = layer.combine_and_normalize(
                output, residuals, after.hc_norm
            )
            taken.append(isinstance(prepared, hyperconnection._PendingInject))
        return mixer.mix(streams, prepared_norm=prepared)[0], streams

    with torch.no_grad():
        with patch.object(
            hyperconnection, "hc_mix_opt_prefill", wraps=hc_mix_opt_prefill
        ) as prefill:
            embeds.copy_(_bf16(bucket, HS))
            forward()
            graph = BreakableCUDAGraph()
            # A capture may not run on the default stream; replays may.
            with BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()):
                outs = forward()
        assert prefill.call_count == 6 and all(taken)
        for n in (bucket, 15001):
            real[0] = n
            embeds.copy_(_bf16(bucket, HS))
            embeds[n:] = float("nan")
            graph.replay()
            got = [t[:n].clone() for t in outs]
            for a, b in zip(got, forward()):
                assert torch.isfinite(a).all() and torch.equal(a, b[:n])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
