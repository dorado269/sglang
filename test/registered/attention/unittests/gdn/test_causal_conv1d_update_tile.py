"""causal_conv1d_update at the GDN verify shape (deduplicated conv window): gfx1250's Gluon
kernel, and the channel tile of the Triton kernel where it is kept, give the output, conv
state and window bits of the 256-channel tile."""

import sys
from unittest import mock

import pytest
import torch

from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and is_gfx1250_supported()),
        reason="the tile is chosen on gfx1250 only",
    ),
]

DEVICE = "cuda"
WIDTH, TOKENS = 4, 4


def _case(batch, dim, weight_dtype=torch.bfloat16):
    gen = torch.Generator(device=DEVICE).manual_seed(batch + dim)

    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, generator=gen).to(torch.bfloat16)

    slots = batch + 3
    return dict(
        x=rand(batch, TOKENS, dim).transpose(1, 2),
        conv_state=rand(slots, dim, WIDTH - 1),
        weight=rand(dim, WIDTH).to(weight_dtype),
        window_storage=rand(slots, dim, TOKENS + WIDTH - 2),
        conv_state_indices=torch.randperm(slots, device=DEVICE, generator=gen)[
            :batch
        ].int(),
        intermediate_state_indices=torch.randperm(slots, device=DEVICE, generator=gen)[
            :batch
        ].int(),
    )


def _update(x, conv_state, weight, window_storage, **indices):
    result = _run(x, conv_state.clone(), weight, window_storage.clone(), **indices)
    torch.cuda.synchronize()
    return result


def _run(x, conv_state, weight, window_storage, **indices):
    from sglang.kernels.ops.mamba import causal_conv1d_triton as mod

    slot, channel, col = window_storage.stride()
    window = window_storage.as_strided(
        (window_storage.shape[0], TOKENS, window_storage.shape[1], WIDTH - 1),
        (slot, col, channel, col),
    )
    kernel, tiles = mod._causal_conv1d_update_kernel, []

    class Spy:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                tiles.append(kwargs["BLOCK_N"])
                return kernel[grid](*args, **kwargs)

            return launch

    with mock.patch.object(mod, "_causal_conv1d_update_kernel", Spy()):
        out = mod.causal_conv1d_update(
            x,
            conv_state,
            weight,
            None,
            "silu",
            intermediate_conv_window=window,
            **indices,
        )
    return tiles, (out, conv_state, window_storage)


@pytest.mark.parametrize("batch", [1, 4, 6, 7, 16, 24])
@pytest.mark.parametrize("dim", [10240, 1000])
def test_tile_equals_256_channels(batch, dim):
    from sglang.kernels.ops.mamba import causal_conv1d_triton as mod

    case = _case(batch, dim)
    with mock.patch.object(mod, "gfx1250_kernels", return_value=None):
        with mock.patch.object(mod, "is_gfx1250_supported", return_value=False):
            tiles, reference = _update(**case)
        assert tiles == [256]
        tiles, tiled = _update(**case)
        assert tiles == [128]
    for a, b in zip(reference, tiled):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert not torch.equal(reference[1], case["conv_state"])


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("batch", [1, 5, 24, 100])
def test_gluon_kernel_equals_triton(batch, weight_dtype):
    """Taken for the model's shape, eagerly and in a graph; a padding row of the batch
    changes neither state nor window."""
    from sglang.kernels.ops.mamba import causal_conv1d_triton as mod

    case = _case(batch, 10240, weight_dtype)
    live = torch.ones(batch, dtype=torch.bool, device=DEVICE)
    if batch > 1:
        case["conv_state_indices"][1] = mod.PAD_SLOT_ID
        live[1] = False
    with mock.patch.object(mod, "gfx1250_kernels", return_value=None):
        tiles, reference = _update(**case)
    assert tiles == [128]
    tiles, eager = _update(**case)
    assert tiles == []
    # Everything the graph reads or writes outlives its replay.
    graph, fixed = torch.cuda.CUDAGraph(), {k: v.clone() for k, v in case.items()}
    with torch.cuda.graph(graph):
        _, captured = _run(**fixed)
    fixed["conv_state"].copy_(case["conv_state"])
    fixed["window_storage"].copy_(case["window_storage"])
    graph.replay()
    torch.cuda.synchronize()
    for result in (eager, captured):
        for i, (a, b) in enumerate(zip(reference, result)):
            a, b = (x[live] if i == 0 else x for x in (a, b))
            assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("change", ["bias", "tokens", "activation", "strided"])
def test_other_calls_keep_the_triton_kernel(change):
    from sglang.kernels.ops.mamba.causal_conv1d_gfx1250 import supports

    case = _case(2, 10240)
    storage = case.pop("window_storage")
    slot, channel, col = storage.stride()
    args = dict(
        case,
        bias=None,
        activation="silu",
        num_accept_tokens=None,
        window=storage.as_strided(
            (storage.shape[0], TOKENS, storage.shape[1], WIDTH - 1),
            (slot, col, channel, col),
        ),
        window_indices=case["intermediate_state_indices"],
    )
    del args["intermediate_state_indices"]
    assert supports(**args)
    if change == "bias":
        args["bias"] = args["weight"][:, 0]
    elif change == "tokens":
        args["x"] = args["x"][..., :3]
    elif change == "activation":
        args["activation"] = None
    else:
        args["conv_state"] = args["conv_state"].repeat(1, 1, 2)[..., ::2]
    assert not supports(**args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
