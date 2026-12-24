"""The Gluon ReplaySSM verify of gfx1250, called as the GDN backend calls it."""

from functools import partial
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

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

H, HV, D, RING, WINDOW = 16, 48, 128, 16, 4
DEVICE, DTYPE = "cuda", torch.bfloat16
RINGS = (
    "replayssm_d",
    "replayssm_k",
    "replayssm_g",
    "replayssm_rawv",
    "replayssm_rawk",
)


def _case(rows, seed):
    """Row i holds i % 9 committed records; what lies past them is rejected (NaN). Row 1
    is a padding row of a graph (no state slot)."""
    gen = torch.Generator(DEVICE).manual_seed(seed)

    def rand(*shape, scale=1.0, dtype=DTYPE):
        return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).to(dtype)

    slots, tokens = rows + 3, rows * WINDOW
    key = F.normalize(rand(slots, H, RING, D, dtype=torch.float32), dim=-1)
    cache = SimpleNamespace(
        temporal=rand(slots, HV, D, D, scale=0.05),
        replayssm_d=rand(slots, HV, RING, D, scale=0.1),
        replayssm_k=key.to(DTYPE),
        replayssm_g=-rand(slots, HV, RING, scale=0.1, dtype=torch.float32).abs(),
        replayssm_rawv=rand(slots, HV, RING, D, scale=1e-4),
        replayssm_rawk=(key - key.to(DTYPE).float()).to(DTYPE),
        replayssm_beta=None,
    )
    units, state_ids = (
        torch.randperm(rows + 1, device=DEVICE, generator=gen)[:rows] for _ in range(2)
    )
    units, state_ids = units + 1, state_ids.int()
    if rows > 1:
        state_ids[1] = -1
    history = torch.zeros(slots, dtype=torch.int32, device=DEVICE)
    history[units] = torch.arange(rows, device=DEVICE).int() % 9
    pool = SimpleNamespace(
        replayssm_spec_write_pos=history,
        replayssm_cache_base=torch.randint(
            RING, (slots,), device=DEVICE, dtype=torch.int32, generator=gen
        ),
        replayssm_is_flush=torch.zeros(slots, dtype=torch.int8, device=DEVICE),
    )
    logical = torch.arange(RING, device=DEVICE) - pool.replayssm_cache_base[:, None]
    dead = (logical % RING >= history[:, None])[:, None]
    for name in RINGS:
        ring = getattr(cache, name)
        mask = dead if ring.dim() == 3 else dead[..., None]
        ring.masked_fill_(mask, float("nan"))
    layer = SimpleNamespace(
        num_k_heads=H,
        num_v_heads=HV,
        head_k_dim=D,
        head_v_dim=D,
        A_log=torch.log(rand(HV, dtype=torch.float32).abs() * 8 + 1),
        dt_bias=rand(HV, dtype=torch.float32),
    )
    # The three views the backend splits a packed projection into.
    packed = rand(tokens, (2 * H + HV) * D)
    query, key, value = packed.split([H * D, H * D, HV * D], dim=-1)
    gates = rand(tokens, 2 * HV)
    call = dict(
        layer=layer,
        query=query.view(1, tokens, H, D),
        key=key.view(1, tokens, H, D),
        value=value.view(1, tokens, HV, D),
        a=gates[:, :HV],
        b=gates[:, HV:],
        mamba_pool=pool,
        layer_cache=cache,
        cache_indices=state_ids,
        replay_indices=units,
        query_start_loc=torch.arange(rows + 1, device=DEVICE).int() * WINDOW,
        draft_token_num=WINDOW,
    )
    return call


def _verify(call):
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    backend = SimpleNamespace(
        _replayssm_verify_cuda=False, _replayssm_verify_num_stages=3
    )
    return GDNAttnBackend._replayssm_target_verify(backend, **call)


def _exact(call):
    """The recurrence in fp64: outputs, and each row's state after its window."""
    layer, cache, pool = call["layer"], call["layer_cache"], call["mamba_pool"]
    rows, f64 = call["replay_indices"].numel(), torch.float64
    q, k, v = (
        call[name].reshape(rows, WINDOW, -1, D).to(f64)
        for name in ("query", "key", "value")
    )
    q, k = (x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt() for x in (q, k))
    q, k = (x.repeat_interleave(HV // H, 2) for x in (q, k))
    x = call["a"].reshape(rows, WINDOW, HV).to(f64) + layer.dt_bias.to(f64)
    g = -layer.A_log.to(f64).exp() * torch.log1p(x.exp())
    beta = call["b"].reshape(rows, WINDOW, HV).to(f64).sigmoid()
    state = cache.temporal[call["cache_indices"].long()].to(f64)
    state = _replay(call, state, pool.replayssm_spec_write_pos)
    out = []
    for t in range(WINDOW):
        state = state * g[:, t].exp()[..., None, None]
        d = beta[:, t, :, None] * (v[:, t] - (state @ k[:, t, ..., None])[..., 0])
        state = state + d[..., None] * k[:, t][..., None, :]
        out.append((state @ q[:, t, ..., None])[..., 0] * D**-0.5)
    return torch.stack(out, 1), state


def _replay(call, state, history):
    """``state`` with the first ``history`` ring records of every row folded in."""
    cache, units = call["layer_cache"], call["replay_indices"]
    base = call["mamba_pool"].replayssm_cache_base
    for row, unit in enumerate(units.tolist()):
        for i in range(int(history[unit])):
            slot = (int(base[unit]) + i) % RING
            d = cache.replayssm_d[unit, :, slot].double()
            d += cache.replayssm_rawv[unit, :, slot].double()
            k = cache.replayssm_k[unit, :, slot].double()
            k += cache.replayssm_rawk[unit, :, slot].double()
            k = k.repeat_interleave(HV // H, 0)
            decay = cache.replayssm_g[unit, :, slot].double().exp()
            state[row] = state[row] * decay[:, None, None] + d[..., None] * k[:, None]
    return state


def _errors(call, out, exact):
    live = call["cache_indices"] >= 0
    exact_out, exact_state = (x[live] for x in exact)
    out = out.reshape(-1, WINDOW, HV, D)
    assert (out[~live] == 0).all()
    history = call["mamba_pool"].replayssm_spec_write_pos + WINDOW
    state = call["layer_cache"].temporal[call["cache_indices"].long()].double()
    state = _replay(call, state, history)[live]
    return tuple(
        float((x.double() - y).norm() / y.norm())
        for x, y in ((out[live], exact_out), (state, exact_state))
    )


@pytest.mark.parametrize("rows", [1, 2, 12, 40])
def test_backend_call_takes_the_kernel_and_is_as_exact_as_triton(rows):
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    call = _case(rows, seed=rows)
    exact, cache = _exact(call), call["layer_cache"]
    before = {name: getattr(cache, name).clone() for name in RINGS}
    with mock.patch.object(gdn, "_gfx1250_verify", return_value=None):
        triton = _errors(call, _verify(call), exact)
    for name in RINGS:
        getattr(cache, name).copy_(before[name])

    with mock.patch.object(gdn, "gdn_replayssm_spec_circular_kernel", None):
        out = _verify(call)
        gluon = _errors(call, out, exact)
        first = [x.clone() for x in (out, *(getattr(cache, n) for n in RINGS))]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = _verify(call)
    for name in RINGS:
        getattr(cache, name).copy_(before[name])
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(first, (replayed, *(getattr(cache, n) for n in RINGS))):
        assert torch.equal(a.nan_to_num(7.0), b.nan_to_num(7.0))
    assert gluon[0] <= triton[0] * 1.02 and gluon[1] <= triton[1] * 1.02, (
        gluon,
        triton,
    )


def _forward_extend(rows):
    """The backend's whole target verify, the packed projection to the output, with the
    conv window it leaves for the commit."""
    from sglang.srt.layers.attention.linear.gdn_backend import (
        GDNAttnBackend,
        causal_conv1d_update,
    )
    from sglang.srt.mem_cache.memory_pool import MambaPool

    call = _case(rows, seed=rows)
    gen = torch.Generator(DEVICE).manual_seed(1)
    layer, pool = call["layer"], call["mamba_pool"]
    dim, slots = (2 * H + HV) * D, call["layer_cache"].temporal.shape[0]
    storage = torch.zeros(slots, dim, WINDOW + 2, device=DEVICE, dtype=DTYPE)
    slot, channel, _ = storage.stride()
    cache = MambaPool.SpeculativeState(
        **vars(call["layer_cache"]),
        conv=[torch.randn(slots, dim, 3, device=DEVICE, generator=gen).to(DTYPE)],
        intermediate_ssm=None,
        intermediate_conv_window=[
            storage.as_strided((slots, WINDOW, dim, 3), (slot, 1, channel, 1))
        ],
    )
    vars(layer).update(
        layer_id=0,
        q_dim=H * D,
        k_dim=H * D,
        v_dim=HV * D,
        num_q_heads=H,
        head_q_dim=D,
        activation="silu",
        bias=None,
        conv_weights=torch.randn(dim, 4, device=DEVICE, generator=gen).to(DTYPE) * 0.5,
    )
    vars(pool).update(replayssm_spec_fold=False, replayssm_is_kda=False)
    convolve = mock.Mock(side_effect=causal_conv1d_update)
    backend = SimpleNamespace(
        prefill_graph_metadata=None,
        mis_metadata=None,
        forward_metadata=SimpleNamespace(
            query_start_loc=call["query_start_loc"],
            mamba_cache_indices=call["cache_indices"],
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            retrieve_parent_token=None,
            verify_scratch_rows=call["replay_indices"],
            request_units=call["replay_indices"],
        ),
        state_layer_cache=lambda layer_id: cache,
        state_pool=pool,
        verify_intermediate_state_indices=None,
        req_to_token_pool=SimpleNamespace(size=slots),
        requires_contiguous_prefill_state=False,
        kernel_dispatcher=SimpleNamespace(verify_conv_update=convolve),
        _use_strided_target_verify_qkv=False,
        _replayssm_verify_cuda=False,
        _replayssm_verify_num_stages=3,
        _replayssm_verify_conv=GDNAttnBackend._replayssm_verify_conv,
    )
    backend._replayssm_target_verify = partial(
        GDNAttnBackend._replayssm_target_verify, backend
    )
    tokens = rows * WINDOW
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        req_pool_indices=None,
        spec_info=SimpleNamespace(draft_token_num=WINDOW),
    )
    out = GDNAttnBackend.forward_extend(
        backend,
        layer,
        batch,
        torch.randn(tokens, dim, device=DEVICE, generator=gen).to(DTYPE),
        call["a"],
        call["b"],
    )
    torch.cuda.synchronize()
    assert out.shape == (1, tokens, HV, D)
    rings = [getattr(cache, name) for name in RINGS]
    return convolve.call_count, storage, [out, *rings]


@pytest.mark.parametrize("rows", [1, 12])
def test_verify_with_its_convolution_equals_two_launches(rows):
    """The window for the commit bit for bit; the norms of q and k add in another order."""
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    launches, window, results = _forward_extend(rows)
    assert launches == 0
    with mock.patch.object(gdn, "gdn_replayssm_verify_conv", return_value=None):
        launches, two_window, two_results = _forward_extend(rows)
    assert launches == 1
    assert torch.equal(window.view(torch.int16), two_window.view(torch.int16))
    for a, b in zip(results[:4], two_results[:4]):
        a, b = a.float(), b.float()
        assert torch.equal(a.isnan(), b.isnan())
        a, b = a.nan_to_num(), b.nan_to_num()
        assert (a - b).norm() <= 1e-3 * b.norm()


def test_short_windows_and_other_states_keep_the_triton_kernel():
    from sglang.kernels.ops.attention.linear import gdn_replayssm_verify_gfx1250 as new

    call = _case(2, seed=0)
    cache = call["layer_cache"]
    args = dict(
        q=call["query"][0],
        v=call["value"][0],
        checkpoint_state=cache.temporal,
        d_cache=cache.replayssm_d,
        k_cache=cache.replayssm_k,
        d_low_cache=cache.replayssm_rawv,
        k_low_cache=cache.replayssm_rawk,
        beta_cache=None,
        query_start_loc=call["query_start_loc"],
        max_spec_len=WINDOW,
        use_qk_l2norm_in_kernel=True,
    )
    assert new.supports(**args)
    assert not new.supports(**{**args, "q": args["q"][:-1]})
    assert not new.supports(**{**args, "checkpoint_state": cache.temporal.float()})
    assert not new.supports(**{**args, "d_low_cache": None})
