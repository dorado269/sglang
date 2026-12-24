"""The Gluon recurrent verify with state snapshots on gfx1250, called as the GDN backend
calls it."""

from unittest import mock

import pytest
import torch

from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and is_gfx1250_supported()),
        reason="the kernel is taken on gfx1250 only",
    ),
]

H, HV, D, WINDOW = 16, 48, 128, 4
DEVICE, DTYPE = "cuda", torch.bfloat16


def _case(rows, padding):
    """``padding`` more rows of a captured graph: no tokens, no state and no snapshot
    slot, their share of the token buffers at the end."""
    gen = torch.Generator(DEVICE).manual_seed(rows)

    def rand(*shape, scale=1.0, dtype=DTYPE):
        return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).to(dtype)

    total = rows + padding
    tokens = total * WINDOW
    qkv = rand(tokens, (2 * H + HV) * D)
    query, key, value = qkv.split([H * D, H * D, HV * D], dim=-1)
    gates = rand(tokens, 2 * HV)
    ids = torch.full((2, total), -1, dtype=torch.int32, device=DEVICE)
    ids[:, :rows] = torch.stack([torch.randperm(rows) for _ in range(2)]).to(DEVICE)
    starts = torch.arange(total + 1, device=DEVICE).clamp(max=rows).int() * WINDOW
    return dict(
        A_log=torch.log(rand(HV, dtype=torch.float32).abs() * 8 + 1),
        dt_bias=rand(HV, dtype=torch.float32),
        q=query.view(1, tokens, H, D),
        k=key.view(1, tokens, H, D),
        v=value.view(1, tokens, HV, D),
        a=gates[:, :HV],
        b=gates[:, HV:],
        ssm_states=rand(rows, HV, D, D, scale=0.05),
        cache_indices=ids[0],
        query_start_loc=starts,
        intermediate_states_buffer=torch.zeros(
            rows, WINDOW, HV, D, D, device=DEVICE, dtype=DTYPE
        ),
        intermediate_state_indices=ids[1],
        cache_steps=WINDOW,
        retrieve_parent_token=None,
    )


def _verify(case):
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

    return TritonGDNKernel().target_verify(**case)


def _errors(case, out, rows):
    """Of the outputs and the snapshots, against the recurrence in fp64."""
    f64, live = torch.float64, slice(0, rows * WINDOW)
    q, k, v = (case[n][0, live].reshape(rows, WINDOW, -1, D).to(f64) for n in "qkv")
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    q, k = (x.repeat_interleave(HV // H, 2) for x in (q, k))
    x = case["a"][live].reshape(rows, WINDOW, HV).to(f64) + case["dt_bias"].to(f64)
    decay = (-case["A_log"].to(f64).exp() * torch.log1p(x.exp())).exp()
    beta = case["b"][live].reshape(rows, WINDOW, HV).to(f64).sigmoid()
    state = case["ssm_states"][case["cache_indices"][:rows].long()].to(f64)
    outputs, states = [], []
    for t in range(WINDOW):
        state = state * decay[:, t, :, None, None]
        d = beta[:, t, :, None] * (v[:, t] - (state @ k[:, t, ..., None])[..., 0])
        state = state + d[..., None] * k[:, t][..., None, :]
        outputs.append((state @ q[:, t, ..., None])[..., 0] * D**-0.5)
        states.append(state)
    snapshots = case["intermediate_states_buffer"]
    snapshots = snapshots[case["intermediate_state_indices"][:rows].long()]
    pairs = (
        (out[0, live].reshape(rows, WINDOW, HV, D), torch.stack(outputs, 1)),
        (snapshots, torch.stack(states, 1)),
    )
    return [float((x.double() - y).norm() / y.norm()) for x, y in pairs]


@pytest.mark.parametrize("rows,padding", [(1, 0), (5, 3), (12, 0), (14, 2)])
def test_backend_call_takes_the_kernel_and_is_as_exact_as_triton(rows, padding):
    from sglang.kernels.ops.attention.linear import (
        fused_sigmoid_gating_recurrent as mod,
    )

    case = _case(rows, padding)
    with mock.patch.object(mod, "gfx1250_kernels", return_value=None):
        triton = _errors(case, _verify(case), rows)
    with mock.patch.object(mod, "fused_sigmoid_gating_delta_rule_update_kernel", None):
        case["intermediate_states_buffer"].zero_()
        out = _verify(case)
        gluon = _errors(case, out, rows)
        first = out.clone(), case["intermediate_states_buffer"].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _verify(case)
    case["intermediate_states_buffer"].zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, first[0])
    assert torch.equal(case["intermediate_states_buffer"], first[1])
    assert (out[0, rows * WINDOW :] == 0).all()
    assert all(x <= y * 1.02 for x, y in zip(gluon, triton)), (gluon, triton)


def test_state_updating_and_tree_calls_keep_the_triton_kernel():
    """A decode writes its state in place, and a tree verify restarts from the parent's
    snapshot: the kernel does neither."""
    from sglang.kernels.ops.attention.linear import (
        fused_sigmoid_gating_recurrent as mod,
    )

    case = _case(2, 0)
    parents = torch.tensor([[0, 0, 1, 2]] * 2, dtype=torch.int32, device=DEVICE)
    chain = _verify(case)
    with mock.patch.object(mod, "gfx1250_kernels") as kernels:
        tree = _verify({**case, "retrieve_parent_token": parents})
        kernels.assert_not_called()
    assert torch.allclose(tree.float(), chain.float(), atol=1e-2)
