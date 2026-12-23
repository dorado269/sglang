"""Qwen3.8-Flash-Next decode MoE routing through aiter's front end on gfx1250.

Up to 128 rows the router runs its GEMM alone and aiter's front end routes, lays out
the expert rows and quantizes them from those logits, in one launch. Against the fused
router with slot claims plus aiter's quant kernel on the same rows: bit-equal topk_ids,
topk_weights, psum, FP8 rows and e8m0 scales. Routing for experts 640 wide and padded
to 768 equals the router's, and the grouped MoE output with the front end equals the
one with the router's slot claims (768 wide), eager and under CUDA-graph replay. Past
128 rows, and with an aiter that has no front end or one whose geometry does not take
the expert width, the router's slot claims are handed over as before.
"""

import contextlib
import functools
import importlib
import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=240, suite="base-b-test-1-gpu-small-amd")

FE_MODULE = "aiter.ops.flydsl.kernels.moe_qwen38_frontend_gfx1250"
HIDDEN, EXPERTS, SLOTS = 2560, 513, 11
MS = [1, 2, 5, 8, 9, 16, 33, 64, 100, 128]
# aiter's grouped GEMM launches key their cached kernels without N, which is all that
# tells 640- and 768-wide experts apart: the MoE runs at one width per process.
MOE_WIDTH = 768


def _gfx1250():
    return torch.cuda.is_available() and is_hip() and is_gfx1250_supported()


def _has_front_end():
    try:
        importlib.import_module(FE_MODULE)
    except ImportError:
        return False
    return True


GFX1250 = _gfx1250()
HAS_FRONT_END = GFX1250 and _has_front_end()


@contextlib.contextmanager
def _aiter_without_front_end():
    """Imports of the front-end module fail, as with an aiter that predates it."""
    import aiter.ops.flydsl.kernels as pkg

    name = FE_MODULE.rsplit(".", 1)[1]
    saved = pkg.__dict__.pop(name, None)
    try:
        with patch.dict(sys.modules, {FE_MODULE: None}):
            yield
    finally:
        if saved is not None:
            setattr(pkg, name, saved)


def _rows(m, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(m, HIDDEN, generator=g) * 1.5).bfloat16().cuda()


def _router_weights(seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    gw = (torch.randn(512, HIDDEN, generator=g) * 0.02).bfloat16().cuda()
    sw = (torch.randn(1, HIDDEN, generator=g) * 0.02).bfloat16().cuda()
    return gw, sw


def _scale_rows(scale, rows, wmma_rep, k=HIDDEN):
    """e8m0 bytes (len(rows), k // 32) of grouped rows from the interleaved layout."""
    dw = scale.reshape(-1).view(torch.int32)
    sdw = k // 32 // 4
    rows = rows.long()
    rpt = 16 * wmma_rep
    tile, rit = rows // rpt, rows % rpt
    base = tile * (sdw * wmma_rep) * 16 + (rit // 16) * 16 + rit % 16
    idx = base[:, None] + torch.arange(sdw, device=rows.device)[None, :] * (
        wmma_rep * 16
    )
    return dw[idx].contiguous().view(torch.uint8).reshape(len(rows), k // 32)


class _Block:
    """The parts of a Qwen2MoeSparseMoeBlock routing_for_block reads."""

    def __init__(self, gw, sw, width, scale=0.73):
        self.gate = types.SimpleNamespace(weight=gw)
        self.shared_expert_gate = types.SimpleNamespace(weight=sw)
        self.num_fused_shared_experts = 1
        self.topk = types.SimpleNamespace(
            topk_config=types.SimpleNamespace(
                top_k=10,
                renormalize=True,
                scoring_func="softmax",
                correction_bias=None,
                use_grouped_topk=False,
                custom_routing_function=None,
                routed_scaling_factor=None,
            )
        )
        self.experts = types.SimpleNamespace(
            w13_weight=torch.empty(1, 2 * width, 1, device="meta"), scheme=None
        )
        self.scale = scale

    def _shared_expert_scale(self):
        return self.scale


@functools.cache
def _layer():
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    width = MOE_WIDTH
    g = torch.Generator(device="cuda").manual_seed(width)

    def rand_u8(shape, lo=0, hi=256):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    w13 = rand_u8((EXPERTS, 2 * width, HIDDEN // 2))
    w2 = rand_u8((EXPERTS, HIDDEN, width // 2))
    s13 = rand_u8((EXPERTS, 2 * width, HIDDEN // 32), 120, 124)
    s2 = rand_u8((EXPERTS, HIDDEN, width // 32), 120, 124)
    return dict(
        w1=moe_shuffle_weight(w13, is_guinterleave=True, gate_up=True),
        w2=moe_shuffle_weight(w2),
        s1=moe_shuffle_scale(
            s13, experts_cnt=EXPERTS, is_guinterleave=True, gate_up=True
        ),
        s2=moe_shuffle_scale(s2, experts_cnt=EXPERTS),
        width=width,
    )


def _moe(layer, x, ids, wts):
    from aiter import ActivationType, QuantType, dtypes
    from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_gemm_gfx1250_a8w4

    return grouped_gemm_gfx1250_a8w4(
        x,
        layer["w1"],
        layer["w2"],
        wts,
        ids,
        E=EXPERTS,
        model_dim=HIDDEN,
        inter_dim=layer["width"],
        dtype=torch.bfloat16,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        isG1U1=True,
        doweight_stage1=False,
        w1_scale=layer["s1"],
        w2_scale=layer["s2"],
        expert_mask=None,
        hidden_pad=0,
        intermediate_pad=0,
        bias1=None,
        bias2=None,
    )


@unittest.skipUnless(GFX1250, "gfx1250 Gluon and FlyDSL kernels")
class TestQwen38MoeFrontEnd(CustomTestCase):
    def setUp(self):
        from sglang.kernels.ops.moe import qwen38_router_topk as rt
        from sglang.srt import runtime_context
        from sglang.srt.layers.moe import topk as topk_mod
        from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
            context_manager,
        )

        self.rt = rt
        for target, name, value in (
            (
                runtime_context,
                "get_parallel",
                lambda: types.SimpleNamespace(moe_ep_size=1),
            ),
            (topk_mod, "is_expert_remapping_enabled", lambda: False),
            (topk_mod, "select_experts_hooks_enabled", lambda cfg: False),
            (context_manager, "is_in_tc_piecewise_cuda_graph", lambda: False),
        ):
            p = patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        rt._frontend_geometry.cache_clear()
        self.addCleanup(rt._frontend_geometry.cache_clear)
        self.gw, self.sw = _router_weights()

    def _route(self, block, x):
        """routing_for_block, the kind of presort it handed aiter, and the MoE output
        (None for a block of another width than MOE_WIDTH)."""
        import aiter.ops.flydsl.grouped_moe_gfx1250 as agm

        kinds = []
        register = agm.register_qwen38_presort

        def record(aux):
            kinds.append(None if aux is None else aux["kind"])
            register(aux)

        with patch.object(agm, "register_qwen38_presort", record):
            out = self.rt.routing_for_block(block, x)
        y = None
        try:
            if block.experts.w13_weight.shape[1] == 2 * MOE_WIDTH:
                y = _moe(_layer(), x, out.topk_ids, out.topk_weights)
        finally:
            self.rt.clear_presort()
        return out, kinds, y

    def _without_front_end(self):
        return patch.object(self.rt, "_frontend_geometry", lambda m, inter_dim: None)

    @unittest.skipUnless(HAS_FRONT_END, "aiter without the decode MoE front end")
    def test_front_end_equals_router_and_quant(self):
        from aiter import dtypes
        from aiter.ops.flydsl.moe_kernels import flydsl_moe_fused_quant_preshuffle

        fe = importlib.import_module(FE_MODULE)
        rt = self.rt
        counter = rt.new_counter("cuda")
        counts = rt.new_expert_counts("cuda")
        for m in MS:
            with self.subTest(m=m):
                x = _rows(m, m)
                geo = fe.qwen38_frontend_geometry(m, dtypes.fp8)
                wr, align, cm = geo["wmma_rep"], geo["align"], geo["contiguous_m"]
                wts, ids, logits, (mrows, cnts) = rt.qwen38_router_topk(
                    x, self.gw, self.sw, 0.73, counter, masked=dict(counts=counts)
                )
                psum = torch.empty(EXPERTS, dtype=torch.int32, device="cuda")
                rows = torch.empty(m * SLOTS, dtype=torch.int32, device="cuda")
                pay, sc = flydsl_moe_fused_quant_preshuffle(
                    x.reshape(1, m, HIDDEN),
                    1,
                    cm,
                    wmma_rep=wr,
                    quant_mode="fp8",
                    masked_m=None,
                    topids_to_rows=mrows.view(m, SLOTS),
                    source_topk=SLOTS,
                    tp_psum_params=dict(
                        masked_m=cnts,
                        psum=psum,
                        rows_out=rows,
                        experts=EXPERTS,
                        tile_m=align,
                        route_max_m=m,
                    ),
                )
                got_logits = rt.qwen38_router_logits(x, self.gw, self.sw)
                self.assertTrue(torch.equal(got_logits[:, :513], logits[:, :513]))
                out = fe.qwen38_moe_frontend(got_logits, x, 0.73, **geo)
                self.assertTrue(torch.equal(out["topk_ids"], ids))
                self.assertTrue(
                    torch.equal(
                        out["topk_weights"].view(torch.int32), wts.view(torch.int32)
                    )
                )
                self.assertTrue(torch.equal(out["psum"], psum))
                rf, rr = out["rows_out"].long(), rows.long()
                self.assertTrue(
                    torch.equal(out["payload"][0][rf], pay.reshape(-1, HIDDEN)[rr])
                )
                self.assertTrue(
                    torch.equal(
                        _scale_rows(out["scale"], rf, wr), _scale_rows(sc, rr, wr)
                    )
                )

    @unittest.skipUnless(HAS_FRONT_END, "aiter without the decode MoE front end")
    def test_moe_output_with_the_front_end(self):
        for width in (640, 768):
            block = _Block(self.gw, self.sw, width)
            for m in (1, 4, 8, 12, 64, 128, 129, 186):
                with self.subTest(width=width, m=m):
                    x = _rows(m, 1000 + m)
                    with self._without_front_end():
                        ref, ref_kinds, ref_y = self._route(block, x)
                    out, kinds, y = self._route(block, x)
                    self.assertEqual(ref_kinds, ["masked"])
                    self.assertEqual(kinds, ["fe" if m <= 128 else "masked"])
                    self.assertTrue(torch.equal(out.topk_ids, ref.topk_ids))
                    self.assertTrue(torch.equal(out.topk_weights, ref.topk_weights))
                    if width == MOE_WIDTH:
                        self.assertTrue(torch.equal(y, ref_y))

    @unittest.skipUnless(HAS_FRONT_END, "aiter without the decode MoE front end")
    def test_cuda_graph_replay(self):
        block = _Block(self.gw, self.sw, MOE_WIDTH)
        for m in (4, 64):
            with self.subTest(m=m):
                x = _rows(m, 0)
                self._route(block, x)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    _, kinds, y = self._route(block, x)
                self.assertEqual(kinds, ["fe"])
                for seed in range(1, 4):
                    x.copy_(_rows(m, seed))
                    graph.replay()
                    with self._without_front_end():
                        _, _, ref_y = self._route(block, x.clone())
                    self.assertTrue(torch.equal(y, ref_y))

    def test_aiter_without_a_front_end_keeps_slot_claims(self):
        block = _Block(self.gw, self.sw, MOE_WIDTH)
        x = _rows(8, 5)
        with self._without_front_end():
            _, _, ref_y = self._route(block, x)
        self.rt._frontend_geometry.cache_clear()
        with _aiter_without_front_end():
            _, kinds, y = self._route(block, x)
        self.assertEqual(kinds, ["masked"])
        self.assertTrue(torch.equal(y, ref_y))

    @unittest.skipUnless(HAS_FRONT_END, "aiter without the decode MoE front end")
    def test_front_end_geometry_without_the_width_is_not_used(self):
        fe = importlib.import_module(FE_MODULE)
        geometry = fe.qwen38_frontend_geometry
        block = _Block(self.gw, self.sw, 768)
        x = _rows(8, 6)
        with patch.object(
            fe,
            "qwen38_frontend_geometry",
            lambda token_num, q_dtype_a: geometry(token_num, q_dtype_a),
        ):
            _, kinds, _ = self._route(block, x)
        self.assertEqual(kinds, ["masked"])


if __name__ == "__main__":
    unittest.main()
