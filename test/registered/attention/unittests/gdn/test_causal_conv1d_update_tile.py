"""causal_conv1d_update at the GDN verify shape (deduplicated conv window): gfx1250's channel
tile gives the output, conv state and window bits of the 256-channel tile."""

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


def _case(batch, dim):
    gen = torch.Generator(device=DEVICE).manual_seed(batch + dim)

    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, generator=gen).to(torch.bfloat16)

    slots = batch + 3
    return dict(
        x=rand(batch, TOKENS, dim).transpose(1, 2),
        conv_state=rand(slots, dim, WIDTH - 1),
        weight=rand(dim, WIDTH),
        window_storage=rand(slots, dim, TOKENS + WIDTH - 2),
        conv_state_indices=torch.randperm(slots, device=DEVICE, generator=gen)[
            :batch
        ].int(),
        intermediate_state_indices=torch.randperm(slots, device=DEVICE, generator=gen)[
            :batch
        ].int(),
    )


def _update(x, conv_state, weight, window_storage, **indices):
    from sglang.kernels.ops.mamba import causal_conv1d_triton as mod

    conv_state, window_storage = conv_state.clone(), window_storage.clone()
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
    torch.cuda.synchronize()
    return tiles, (out, conv_state, window_storage)


@pytest.mark.parametrize("batch", [1, 4, 6, 7, 16, 24])
@pytest.mark.parametrize("dim", [10240, 1000])
def test_tile_equals_256_channels(batch, dim):
    from sglang.kernels.ops.mamba import causal_conv1d_triton as mod

    case = _case(batch, dim)
    with mock.patch.object(mod, "is_gfx1250_supported", return_value=False):
        tiles, reference = _update(**case)
    assert tiles == [256]
    tiles, tiled = _update(**case)
    assert tiles == [128]
    for a, b in zip(reference, tiled):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    assert not torch.equal(reference[1], case["conv_state"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
