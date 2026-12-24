"""Slot claims of the fused Qwen3.8 MoE router (qwen38_router_topk with ``masked``): each
expert's count equals its routes in topk_ids (11 per row, shared expert 512 included), the
slots claimed in an expert are exactly 0..count-1, every masked row is slot + expert * M,
and the routing itself equals the unclaimed launch. The router zeroes the counts itself:
the second launch reuses them as the first left them. Grids of 33 to 528 programs."""

import pytest
import torch

from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_hip() and is_gfx1250_supported()),
    reason="gfx1250 Gluon kernel",
)

MS = [1, 2, 7, 16, 33, 64, 65, 100, 128, 129, 186, 200, 256]


@pytest.mark.parametrize("m", MS)
def test_slot_claims_match_the_routes(m: int) -> None:
    from sglang.kernels.ops.moe import qwen38_router_topk as rt

    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, rt.HIDDEN, device="cuda", generator=g).bfloat16()
    gw = (
        torch.randn(rt.N_ROUTED, rt.HIDDEN, device="cuda", generator=g) * 0.02
    ).bfloat16()
    sw = (torch.randn(1, rt.HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
    assert rt.supported(x, gw, sw)
    counter = rt.new_counter(x.device)
    counts = rt.new_expert_counts(x.device)
    experts = rt.N_ROUTED + 1
    for _ in range(2):  # counts and grid-barrier counter as the last launch left them
        wts, ids, _, (rows, got) = rt.qwen38_router_topk(
            x, gw, sw, 1.0, counter, masked=dict(counts=counts)
        )
        ref_wts, ref_ids, _ = rt.qwen38_router_topk(x, gw, sw, 1.0, counter)
        assert torch.equal(ids, ref_ids) and torch.equal(wts, ref_wts)
        flat = ids.reshape(-1).long()
        assert torch.equal(
            got[:experts].long(), torch.bincount(flat, minlength=experts)
        )
        assert int(got.sum()) == m * (rt.TOPK + 1) and not got[experts:].any()
        slots = rows.long() - flat * m
        # Sorting by (expert, slot) must give 0..count-1 within every expert.
        order = torch.argsort(flat * (rt.TOPK + 1) * m + slots)
        starts = torch.cumsum(got[:experts].long(), 0) - got[:experts].long()
        expect = torch.arange(flat.numel(), device="cuda") - starts[flat[order]]
        assert torch.equal(slots[order], expect)


@pytest.mark.parametrize("m", [1, 17, 48, 100, 186])
def test_logits_buffer_holds_whole_tiles(m: int) -> None:
    """The GEMM stores its 16-row tiles unmasked, also the last, partial one."""
    from sglang.kernels.ops.moe import qwen38_router_topk as rt

    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, rt.HIDDEN, device="cuda", generator=g).bfloat16()
    gw = (
        torch.randn(rt.N_ROUTED, rt.HIDDEN, device="cuda", generator=g) * 0.02
    ).bfloat16()
    sw = (torch.randn(1, rt.HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
    rows = -(-m // 16) * 16
    for logits in (
        rt.qwen38_router_logits(x, gw, sw),
        rt.qwen38_router_topk(x, gw, sw, 1.0, rt.new_counter(x.device))[2],
    ):
        assert logits.shape == (m, rt.N_ROUTED + 16) and logits.is_contiguous()
        assert logits.untyped_storage().nbytes() >= rows * (rt.N_ROUTED + 16) * 4
        exact = x.double() @ torch.cat([gw, sw]).double().T
        torch.testing.assert_close(
            logits[:, : rt.N_ROUTED + 1].double(), exact, rtol=0.02, atol=0.02
        )
