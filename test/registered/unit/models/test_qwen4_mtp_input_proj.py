"""Qwen4 MTP draft input (both paths taken on gfx1250): mtp_fused_norm_linear against an
fp32 reference of the unfused sequence (two GemmaRMSNorm, fc_embedding, fc_hidden,
broadcast add), and the embedding row gather against F.embedding."""

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.models.qwen4_exp_mtp import (
    _embed_rows,
    mtp_fused_norm_linear,
    mtp_fused_norm_linear_supported,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, suite="stage-b-test-1-gpu-small")
register_amd_ci(est_time=20, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

H, HC, EPS = 2560, 4, 1e-6


def _gemma_rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * (1.0 + w.float())


def _weights(seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ge = (torch.randn(H, device="cuda", generator=g) * 0.1).bfloat16()
    # the hidden norm spans all HC streams of a token: its weight has HC * H entries
    gh = (torch.randn(HC * H, device="cuda", generator=g) * 0.1).bfloat16()
    we = (torch.randn(H, H, device="cuda", generator=g) * H**-0.5).bfloat16()
    wh = (torch.randn(H, H, device="cuda", generator=g) * H**-0.5).bfloat16()
    return ge, gh, we, wh


@pytest.mark.parametrize("t", [1, 2, 4, 8, 16, 24, 40, 96])
def test_fused_input_proj_matches_reference(t: int) -> None:
    assert mtp_fused_norm_linear_supported(H, HC, t, torch.bfloat16)
    ge, gh, we, wh = _weights(0)
    g = torch.Generator(device="cuda").manual_seed(t)
    xe = torch.randn(t, H, device="cuda", generator=g).bfloat16()
    xh = torch.randn(t, HC * H, device="cuda", generator=g).bfloat16()

    ref_e = _gemma_rms(xe, ge) @ we.float().t()
    ref_h = _gemma_rms(xh, gh).view(t * HC, H) @ wh.float().t()
    ref = (ref_h.view(t, HC, H) + ref_e[:, None, :]).view(t, HC * H)

    # the unfused bf16 path, for the error budget
    old_e = F.linear(_gemma_rms(xe, ge).bfloat16(), we)
    old_h = F.linear(_gemma_rms(xh, gh).bfloat16().view(t * HC, H), wh)
    old = (old_h.view(t, HC, H) + old_e[:, None, :]).view(t, HC * H)

    out = mtp_fused_norm_linear(xe, xh, ge, gh, we, wh, EPS, EPS, HC)
    scale = ref.square().mean().sqrt()
    err_new = ((out.float() - ref).abs().max() / scale).item()
    err_old = ((old.float() - ref).abs().max() / scale).item()
    assert err_new <= 1.25 * err_old + 1e-3, (err_new, err_old)


def test_fused_input_proj_rejects_wrong_weight_shapes() -> None:
    ge, gh, we, wh = _weights(0)
    xe = torch.randn(4, H, device="cuda").bfloat16()
    xh = torch.randn(4, HC * H, device="cuda").bfloat16()
    with pytest.raises(AssertionError):
        mtp_fused_norm_linear(xe, xh, ge, gh[:H], we, wh, EPS, EPS, HC)


def test_fused_input_proj_shape_guard() -> None:
    assert not mtp_fused_norm_linear_supported(2560 + 64, HC, 4, torch.bfloat16)
    assert not mtp_fused_norm_linear_supported(H, 3, 4, torch.bfloat16)
    assert not mtp_fused_norm_linear_supported(H, HC, 4, torch.float32)
    assert not mtp_fused_norm_linear_supported(H, HC, 97, torch.bfloat16)


def test_fused_input_proj_counters_per_stream_and_graph_replay() -> None:
    # split-K at every row count: the tile counters are reused by the next launch.
    from sglang.srt.models import qwen4_exp_mtp as m

    ge, gh, we, wh = _weights(0)
    g = torch.Generator(device="cuda").manual_seed(7)
    xe = torch.randn(4, H, device="cuda", generator=g).bfloat16()
    xh = torch.randn(4, HC * H, device="cuda", generator=g).bfloat16()
    args = (xe, xh, ge, gh, we, wh, EPS, EPS, HC)
    device = xe.device
    first = m._mtp_fused_counters(device)
    eager = mtp_fused_norm_linear(*args)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        assert m._mtp_fused_counters(device).data_ptr() != first.data_ptr()
        assert torch.equal(mtp_fused_norm_linear(*args), eager)
    torch.cuda.current_stream().wait_stream(side)
    # A capture on a stream without counters gets a set of its own, not kept.
    kept = {c.data_ptr() for c in m._MTP_FUSED_COUNTERS.values()}
    graph, capture = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=capture):
        assert m._mtp_fused_counters(device).data_ptr() not in kept
        out = mtp_fused_norm_linear(*args)
    assert {c.data_ptr() for c in m._MTP_FUSED_COUNTERS.values()} == kept
    # A warmup on the capture stream allocates the set the capture then takes.
    warm_graph, warm_stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.stream(warm_stream):
        warm = m._mtp_fused_counters(device)
    with torch.cuda.graph(warm_graph, stream=warm_stream):
        assert m._mtp_fused_counters(device).data_ptr() == warm.data_ptr()
        warm_out = mtp_fused_norm_linear(*args)
    for _ in range(3):
        graph.replay()
        warm_graph.replay()
        assert torch.equal(out, eager) and torch.equal(warm_out, eager)
    assert not first.any() and not warm.any()


def test_fused_input_proj_capture_without_warmup(monkeypatch) -> None:
    # No counters yet when the capture starts: the graph zeroes a set of its own at every
    # replay, and the shared table stays empty.
    from sglang.srt.models import qwen4_exp_mtp as m

    ge, gh, we, wh = _weights(0)
    g = torch.Generator(device="cuda").manual_seed(8)
    xe = torch.randn(4, H, device="cuda", generator=g).bfloat16()
    xh = torch.randn(4, HC * H, device="cuda", generator=g).bfloat16()
    args = (xe, xh, ge, gh, we, wh, EPS, EPS, HC)
    eager = mtp_fused_norm_linear(*args)
    monkeypatch.setattr(m, "_MTP_FUSED_COUNTERS", {})
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        out = mtp_fused_norm_linear(*args)
    assert not m._MTP_FUSED_COUNTERS
    for _ in range(3):
        out.zero_()
        graph.replay()
        assert torch.equal(out, eager)


@pytest.mark.parametrize("compiling", [False, True])
def test_input_fusion_is_unfused_under_torch_compile(monkeypatch, compiling) -> None:
    from types import SimpleNamespace

    from sglang.srt.models import qwen4_exp_mtp as m

    class Norm(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight, self.variance_epsilon = weight, EPS

        def forward(self, x):
            return _gemma_rms(x, self.weight).to(x.dtype)

    ge, gh, we, wh = _weights(0)
    fc_e, fc_h = (torch.nn.Linear(H, H, bias=False, device="meta") for _ in range(2))
    fc_e.weight = torch.nn.Parameter(we, requires_grad=False)
    fc_h.weight = torch.nn.Parameter(wh, requires_grad=False)
    model = SimpleNamespace(
        hc_count=HC,
        hidden_size=H,
        fc_embedding=fc_e,
        fc_hidden=fc_h,
        pre_fc_norm_embedding=Norm(ge),
        pre_fc_norm_hidden=Norm(gh),
    )
    fused = []

    def spy(*args):
        fused.append(1)
        return mtp_fused_norm_linear(*args)

    monkeypatch.setattr(m, "_is_gfx1250", True)
    monkeypatch.setattr(m, "mtp_fused_norm_linear", spy)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    xe = torch.randn(4, H, device="cuda").bfloat16()
    xh = torch.randn(4, HC * H, device="cuda").bfloat16()
    fuse = m.Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared
    assert fuse(model, xe, xh).shape == (4, HC * H)
    assert bool(fused) is not compiling


@pytest.mark.parametrize("n", [1, 4, 16, 48])
def test_embed_gather_matches_embedding(n: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(n)
    table = torch.randn(4096, H, device="cuda", generator=g).bfloat16()
    ids = torch.randint(0, 4096, (n,), device="cuda", generator=g)
    assert torch.equal(_embed_rows(table, ids), F.embedding(ids, table))


def test_embed_gather_out_of_range_ids_give_zeros() -> None:
    table = torch.randn(64, H, device="cuda").bfloat16()
    ids = torch.tensor([3, -1, 64, 10**6, 5], device="cuda")
    out = _embed_rows(table, ids)
    assert torch.equal(out[0], table[3]) and torch.equal(out[4], table[5])
    assert not out[1:4].any()


@pytest.mark.parametrize("t", [100, 168, 668, 2000])
def test_unfused_projections_take_the_tuned_gemm(t: int) -> None:
    """Above the fused kernel's rows, gfx1250 runs both projections on aiter's tuned BF16
    GEMMs: as close to an FP64 product as hipBLASLt's."""
    from unittest.mock import patch

    from sglang.srt.models import qwen4_exp_mtp as m
    from sglang.srt.utils.aiter import use_aiter
    from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

    if not (m._is_gfx1250 and use_aiter()):
        pytest.skip("aiter's rows for this shape are gfx1250's")
    from aiter.tuned_gemm import tgemm

    install_aiter_tuned_tables()
    layer = torch.nn.Linear(H, H, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.weight.data = _weights(0)[2]
    x = torch.randn(t, HC, H, device="cuda").bfloat16()
    with patch.object(tgemm, "mm", wraps=tgemm.mm) as gemm:
        out = m._linear(layer, x)
    assert gemm.call_count == 1 and out.shape == x.shape
    ref = x.double() @ layer.weight.double().t()
    error = lambda y: ((y.double() - ref).norm() / ref.norm()).item()
    assert error(out) <= error(layer(x)) * 1.001
