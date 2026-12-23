"""Qwen3.8-Flash-Next prefill routing on gfx1250: top-k gating softmax and the
shared-expert append in one Gluon launch.

Against the pair the served path runs (aiter topk_softmax, renormalized, then
fused_append_shared_experts_with_weights with the shared gate fused): bit-equal ids and
weights over BF16 ties, +-0, denormals, infinities, NaNs and rows without a finite logit,
at 2, 4 and 8 rows per program. Also the block conditions under which the served pair
runs instead.
"""

import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

E, H = 512, 2560


def _gfx1250():
    return torch.cuda.is_available() and is_hip() and is_gfx1250_supported()


def _served(logits, x, sw, scale):
    import aiter

    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        fused_append_shared_experts_with_weights,
    )

    m = logits.shape[0]
    w = torch.empty(m, 10, dtype=torch.float32, device="cuda")
    i = torch.empty(m, 10, dtype=torch.int32, device="cuda")
    tei = torch.empty(m, 10, dtype=torch.int32, device="cuda")
    aiter.topk_softmax(w, i, tei, logits.float(), True)
    ids, wts = fused_append_shared_experts_with_weights(
        i, w, None, 1, N=E, fuse_gate=True, hidden_states=x, gate_weight=sw, scale=scale
    )
    return wts, ids


def _inputs(m, kind, g):
    x = (torch.randn(m, H, generator=g, device="cuda") * 0.5).bfloat16()
    if kind == "gemm":
        wr = (torch.randn(E, H, generator=g, device="cuda") * 0.03).bfloat16()
        logits = x @ wr.t()
    elif kind == "ties":
        logits = torch.randint(-3, 4, (m, E), generator=g, device="cuda").bfloat16()
    elif kind == "wide":
        logits = (torch.randn(m, E, generator=g, device="cuda") * 40).bfloat16()
    elif kind == "tiny":
        # BF16 denormals (aiter compares them as 0) next to normal values and zeros.
        logits = (torch.randn(m, E, generator=g, device="cuda") * 1e-38).bfloat16()
        logits[0::3, :5] = torch.randn(
            logits[0::3, :5].shape, generator=g, device="cuda"
        ).bfloat16()
        logits[1::3, 7] = 0.0
        logits[1::3, 8] = -0.0
        logits[2::3, 300] = -1e-30
    else:
        logits = torch.randn(m, E, generator=g, device="cuda").bfloat16()
        logits[0::7, ::3] = float("-inf")
        logits[1::7, :] = float("-inf")
        logits[2::7, 5:500] = float("-inf")
        logits[3::7, 17] = float("nan")
        logits[3::7, 40] = float("inf")
        logits[4::7, :] = 0.0
        logits[4::7, 1::2] = -0.0
        logits[5::7, :] = float("nan")
        logits[6::7, 100:110] = float("nan")
        logits[6::7, 200:220] = 30.0
    sw = (torch.randn(1, H, generator=g, device="cuda") * 0.03).bfloat16()
    return logits.contiguous(), x, sw


class _Block:
    """The parts of a Qwen2MoeSparseMoeBlock topk_append_for_block reads."""

    def __init__(self, sw, **over):
        from sglang.srt.layers.moe.topk import TopKOutputFormat

        cfg = dict(
            top_k=10,
            num_shared_topk_slots=0,
            renormalize=True,
            scoring_func="softmax",
            correction_bias=None,
            use_grouped_topk=False,
            custom_routing_function=None,
            routed_scaling_factor=None,
            output_format=TopKOutputFormat.STANDARD,
        )
        cfg.update({k: v for k, v in over.items() if k in cfg})
        self.topk = types.SimpleNamespace(
            topk_config=types.SimpleNamespace(**cfg),
            enable_waterfill=over.get("enable_waterfill", False),
        )
        self.shared_expert_gate = types.SimpleNamespace(weight=sw)
        self.num_fused_shared_experts = over.get("num_fused_shared_experts", 1)
        self.num_experts = over.get("num_experts", E)

    def _shared_expert_scale(self):
        return 0.73


@unittest.skipUnless(_gfx1250(), "gfx1250 Gluon kernel")
class TestQwen38TopkAppend(CustomTestCase):
    def _check(self, m, kind, g, scale=1.0, rows=None):
        from sglang.kernels.ops.moe.qwen38_topk_append import qwen38_topk_append

        logits, x, sw = _inputs(m, kind, g)
        rw, ri = _served(logits, x, sw, scale)
        fw, fi = qwen38_topk_append(logits, x, sw.reshape(-1), scale, rows=rows)
        self.assertTrue(torch.equal(fi, ri))
        self.assertTrue(torch.equal(fw.view(torch.int32), rw.view(torch.int32)))

    def test_bitwise_against_the_served_pair(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        for m in (1, 7, 8, 9, 63, 257, 1000, 1024, 1025, 4093, 16384):
            for kind in ("gemm", "ties", "wide", "edge", "tiny"):
                with self.subTest(m=m, kind=kind):
                    self._check(m, kind, g, scale=0.5 if kind == "gemm" else 1.0)

    def test_rows_per_program(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        for rows in (2, 4, 8):
            for m in (5, 257, 3001):
                for kind in ("gemm", "edge", "tiny"):
                    with self.subTest(rows=rows, m=m, kind=kind):
                        self._check(m, kind, g, rows=rows)

    def test_block_conditions(self):
        from sglang.kernels.ops.moe.qwen38_topk_append import topk_append_for_block
        from sglang.srt import runtime_context
        from sglang.srt.layers.moe import topk as topk_mod
        from sglang.srt.model_executor import forward_context
        from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
            context_manager,
        )

        g = torch.Generator(device="cuda").manual_seed(2)
        logits, x, sw = _inputs(300, "gemm", g)
        rw, ri = _served(logits, x, sw, 0.73)
        env = dict(ep=1, remap=False, hooks=False, piecewise=False, bound=None)

        def run(block, logits=logits):
            bound = env["bound"]
            ctx = types.SimpleNamespace(
                moe_num_token_non_padded=None if bound is None else (lambda: bound)
            )
            with (
                patch.object(
                    runtime_context,
                    "get_parallel",
                    lambda: types.SimpleNamespace(moe_ep_size=env["ep"]),
                ),
                patch.object(
                    topk_mod, "is_expert_remapping_enabled", lambda: env["remap"]
                ),
                patch.object(
                    topk_mod, "select_experts_hooks_enabled", lambda cfg: env["hooks"]
                ),
                patch.object(
                    context_manager,
                    "is_in_tc_piecewise_cuda_graph",
                    lambda: env["piecewise"],
                ),
                patch.object(forward_context, "has_forward_context", lambda: True),
                patch.object(forward_context, "get_forward_context", lambda: ctx),
            ):
                return topk_append_for_block(block, x, logits)

        out = run(_Block(sw))
        self.assertTrue(torch.equal(out.topk_ids, ri))
        self.assertTrue(torch.equal(out.topk_weights, rw))

        for over in (
            dict(num_experts=256),
            dict(num_fused_shared_experts=0),
            dict(top_k=8),
            dict(num_shared_topk_slots=1),
            dict(renormalize=False),
            dict(scoring_func="sigmoid"),
            dict(use_grouped_topk=True),
            dict(routed_scaling_factor=2.5),
            dict(enable_waterfill=True),
        ):
            with self.subTest(block=over):
                self.assertIsNone(run(_Block(sw, **over)))
        for key, value in (
            ("ep", 2),
            ("remap", True),
            ("hooks", True),
            ("piecewise", True),
            ("bound", torch.tensor(7)),
        ):
            with self.subTest(**{key: True}):
                saved = env[key]
                env[key] = value
                try:
                    self.assertIsNone(run(_Block(sw)))
                finally:
                    env[key] = saved
        with self.subTest(logits="fp32"):
            self.assertIsNone(run(_Block(sw), logits.float()))
        with self.subTest(shared_gate=None):
            self.assertIsNone(run(_Block(None)))


if __name__ == "__main__":
    unittest.main()
