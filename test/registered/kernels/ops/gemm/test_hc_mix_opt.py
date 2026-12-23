import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix_opt import (
    MAX_ROWS,
    hc_mix_opt,
    hc_mix_opt_supported,
)
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_hip() and is_gfx1250_supported()),
    reason="hc_mix_opt's kernels are gfx1250 only",
)

HC, HS, R, EPS = 4, 2560, 320, 1e-6
K = HC * HS
# One row, both sides of every tile size, and the largest count.
ROWS = [1, 3, 4, 8, 9, 16, 32, 33, 48, 49, 96, 97, 128, 140, MAX_ROWS]


def _bf16(*shape, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(torch.bfloat16)


def _weights(k=K):
    return _bf16(R, k, scale=0.02), _bf16(k, R, scale=0.05), _bf16(k, scale=0.1)


def _reference(x, w_down, w_up, w_norm, w_inject, pending):
    """FP64, rounded to BF16 where the kernels round."""
    hs = x.shape[1] // HC

    def bf16(t):
        return t.to(torch.bfloat16).double()

    if pending is not None:
        h, y, g = pending
        gate = 2 * torch.sigmoid(g.double() / HC)
        h = h.double().unflatten(-1, (HC, hs))
        x = bf16(h + gate[..., None] * y.double()[:, None]).flatten(-2)
    x = x.double()
    rstd = torch.rsqrt(x.unflatten(-1, (HC, hs)).pow(2).mean(-1) + EPS)
    rstd = rstd.repeat_interleave(hs, dim=1)
    scaled = bf16(x * (1 + w_norm.double())) * rstd
    normed = bf16(x * rstd * (1 + w_norm.double()))
    t = bf16(F.silu(scaled @ w_down.double().T / HC))
    gate = torch.sigmoid(t @ w_up.double().T)
    mixed = (gate * normed).unflatten(-1, (HC, hs)).mean(-2)
    logits = None if w_inject is None else scaled @ w_inject.double().T
    return mixed, logits, x


def _check(rows, hs, inject):
    torch.manual_seed(rows)
    w_down, w_up, w_norm = _weights(HC * hs)
    w_inject = _bf16(HC, HC * hs, scale=0.02) if inject else None
    x = _bf16(rows, HC * hs)
    assert hc_mix_opt_supported(x, w_down, w_up, w_norm, HC, hs, w_inject)
    combine = (_bf16(rows, HC * hs), _bf16(rows, hs), _logits(rows))
    for pending in (None, combine):
        ref_mixed, ref_logits, ref_x = _reference(
            x, w_down, w_up, w_norm, w_inject, pending
        )
        out = x if pending is None else torch.empty_like(x)
        mixed, logits = hc_mix_opt(
            out, w_down, w_up, w_norm, HC, hs, EPS, w_inject, pending
        )
        torch.testing.assert_close(mixed.double(), ref_mixed, rtol=1e-2, atol=5e-3)
        torch.testing.assert_close(out.double(), ref_x, rtol=8e-3, atol=1e-4)
        if inject:
            torch.testing.assert_close(
                logits.double(), ref_logits, rtol=1e-3, atol=1e-3
            )
        else:
            assert logits is None


@pytest.mark.parametrize("inject", [True, False])
@pytest.mark.parametrize("rows", ROWS)
def test_matches_reference(rows, inject):
    _check(rows, HS, inject)


@pytest.mark.parametrize("rows", [4, 16, 128])
def test_hidden_size_that_five_splits_do_not_fit(rows):
    _check(rows, 2048, True)


def _logits(rows):
    return torch.randn(rows, HC, device="cuda") * 3


def test_graphs_with_changing_rows_repeat_bitwise():
    """Chains of different row counts, captured in graphs and replayed in turn, repeat the
    bits of their first run."""
    torch.manual_seed(0)
    layers = [(*_weights(), _bf16(HC, K, scale=0.02)) for _ in range(3)]

    def chain(x):
        pending, outs = None, []
        for w_down, w_up, w_norm, w_inject in layers:
            mixed, logits = hc_mix_opt(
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
    for i in range(2000):
        graphs[i * 7 % len(graphs)][0].replay()
    torch.cuda.synchronize()
    assert wrong.item() == 0


def test_low_rank_declines_a_deferred_combine():
    """Too few N blocks for the chunks of the combined residual: the mix is taken, the
    deferred combine is not, and the caller applies it first."""
    hs, r = 2048, 64
    k = HC * hs
    args = (_bf16(200, k), _bf16(r, k), _bf16(k, r), _bf16(k), HC, hs)
    inject = _bf16(HC, k)
    assert hc_mix_opt_supported(*args, inject_weight=inject)
    assert not hc_mix_opt_supported(*args, inject_weight=inject, pending=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
