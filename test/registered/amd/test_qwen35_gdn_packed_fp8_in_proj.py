"""Quark FP8 GDN packing: actual TP widths, scales, padding and dispatch."""

import os
import types
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")


class _FP8Linear(torch.nn.Module):
    def __init__(self, rows, processed=True, columns=4096):
        super().__init__()
        from sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8 import (
            QuarkW8A8Fp8,
        )

        self.weight = torch.nn.Parameter(
            torch.randn(rows, columns, device="cuda").to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale = torch.nn.Parameter(
            torch.linspace(0.001, 0.1, rows, device="cuda", dtype=torch.float32),
            requires_grad=False,
        )
        self.scheme = QuarkW8A8Fp8(
            {"qscheme": "per_channel"},
            {"qscheme": "per_channel", "is_dynamic": True},
        )
        if processed:
            self.scheme.process_weights_after_loading(self)
        self.bias = None
        self.input_size = 4096
        self.quant_method = object()

    def forward(self, x):
        return self.scheme.apply_weights(self, x), None


@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "ROCm FP8 GEMM")
class TestQwen35GDNPackedFP8InProj(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SGLANG_USE_AITER", "1")
        from sglang.srt.models import qwen3_5

        if not qwen3_5._use_aiter:
            raise unittest.SkipTest("SGLANG_USE_AITER was disabled at import")
        cls.module = qwen3_5
        cls.gdn_cls = qwen3_5.Qwen3_5GatedDeltaNet
        # gfx1250's FP8 GEMM does not serve TP4's 32 b / a columns: that projection stays
        # BF16 there and nothing is packed.
        cls.tp_sizes = (2,) if qwen3_5._is_gfx1250 else (2, 4)

    def make_gdn(
        self,
        tp,
        pp_size=1,
        model_type="qwen3_5_moe_text",
        processed=True,
        widths=(20480, 128),
        columns=4096,
        monokernel=False,
    ):
        qkvz, ba = (_FP8Linear(width // tp, processed, columns) for width in widths)
        gdn = types.SimpleNamespace(
            config=types.SimpleNamespace(model_type=model_type),
            in_proj_qkvz=qkvz,
            in_proj_ba=ba,
            _fused_in_proj_weight=None,
            _fused_in_proj_scale=None,
            _fused_in_proj_sources=None,
            alt_stream=None,
            _fused_input_proj_cpu_enabled=types.SimpleNamespace(value=False),
        )
        for name in (
            "_finalize_fused_fp8_in_proj",
            "_fused_fp8_in_proj_sources_valid",
            "_forward_input_proj_fused_quant_amd",
        ):
            setattr(gdn, name, types.MethodType(getattr(self.gdn_cls, name), gdn))
        with (
            patch.object(
                self.module,
                "get_parallel",
                return_value=types.SimpleNamespace(pp_size=pp_size),
            ),
            patch.object(
                self.module,
                "get_lora",
                return_value=types.SimpleNamespace(enable_lora=False, lora_paths=None),
            ),
            patch.object(
                self.module,
                "get_exec",
                return_value=types.SimpleNamespace(
                    kernel=types.SimpleNamespace(enable_amd_monokernel=monokernel)
                ),
            ),
            patch.dict(os.environ, {"SGLANG_QWEN35_PACKED_IN_PROJ": "1"}),
        ):
            self.gdn_cls.finalize_fused_in_proj(gdn)
        return gdn

    def test_fp8_dispatch_matches_separate_projections(self):
        max_rows = self.module._PACKED_FP8_IN_PROJ_MAX_ROWS
        torch.manual_seed(42)
        for tp in self.tp_sizes:
            gdn = self.make_gdn(tp)
            self.assertIsNotNone(gdn._fused_in_proj_scale)
            self.assertEqual(gdn._fused_in_proj_weight.shape[0] % 64, 0)
            self.assertTrue(gdn._fused_fp8_in_proj_sources_valid())
            for m in (1, 4, 33, 64, 65, 300, max_rows, max_rows + 1):
                with self.subTest(tp=tp, tokens=m):
                    x = torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16)
                    expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
                    for hidden in (x, (x, None, None)):
                        got = self.gdn_cls._forward_input_proj(gdn, hidden)
                        for actual, reference in zip(got, expected):
                            self.assertEqual(actual.shape, reference.shape)
                            error = (actual.float() - reference.float()).norm()
                            self.assertLess(
                                (error / reference.float().norm()).item(), 0.008
                            )
                    if m > max_rows:
                        self.assertTrue(
                            all(torch.equal(a, b) for a, b in zip(got, expected))
                        )

    def test_long_prefill_quantizes_its_input_once(self):
        """Column-parallel projections, which have no input_size_per_partition, share it."""
        if not self.module._is_gfx1250:
            self.skipTest("the shared quantization is gfx1250's")
        gdn = self.make_gdn(self.tp_sizes[-1])
        rows = self.module._PACKED_FP8_IN_PROJ_MAX_ROWS + 1
        x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
        quant = self.module.per_token_group_quant_fp8
        with patch.object(
            self.module, "per_token_group_quant_fp8", wraps=quant
        ) as shared:
            got = self.gdn_cls._forward_input_proj(gdn, x)
        self.assertEqual(shared.call_count, 1)
        expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(got, expected)))

    def test_wide_padding_only_where_the_gemm_is_tuned(self):
        """Tuned at a multiple of 256 columns: the packed weight grows to it, with zero
        rows. Untuned, as at this K: it stays at the multiple of 64."""
        if not self.module._is_gfx1250:
            self.skipTest("the 256-column tiles are gfx1250's")
        tp = self.tp_sizes[-1]
        narrow = self.make_gdn(tp)
        with patch(
            "aiter.ops.gemm_op_a8w8.get_GEMM_config_with_quant_type",
            return_value={"libtype": "flydsl"},
        ) as lookup:
            wide = self.make_gdn(tp)
        width = sum(p.weight.shape[1] for p in (wide.in_proj_qkvz, wide.in_proj_ba))
        self.assertEqual(lookup.call_args.args[1] % 256, 0)
        self.assertEqual(wide._fused_in_proj_weight.shape[0], lookup.call_args.args[1])
        self.assertLess(narrow._fused_in_proj_weight.shape[0] - width, 64)
        self.assertFalse(wide._fused_in_proj_weight[width:].to(torch.float32).any())

    def test_tuned_width_does_not_read_its_padding(self):
        """Qwen3.8-Flash-Next's 16384 + 96 columns take the 256-column tiles' width. The
        added columns are zero weights whose outputs are dropped: q/k/v/z/b/a keep their
        bits against the separate projections, and with garbage in the padding too."""
        from aiter.jit.utils.chip_info import get_cu_num

        from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

        if not self.module._is_gfx1250 or get_cu_num() != 256:
            self.skipTest("the rows are tuned for gfx1250 with 256 CUs")
        install_aiter_tuned_tables()
        gdn = self.make_gdn(
            1, model_type="qwen4_exp_text", widths=(16384, 96), columns=2560
        )
        weight, scale = gdn._fused_in_proj_weight, gdn._fused_in_proj_scale
        self.assertEqual(weight.shape, (16640, 2560))
        self.assertFalse(weight[16480:].float().any())
        torch.manual_seed(0)
        for m in (4, 48, 400, 768):
            with self.subTest(tokens=m):
                x = torch.randn(m, 2560, device="cuda", dtype=torch.bfloat16)
                expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
                for padding in (0.0, 100.0):
                    weight[16480:], scale[16480:] = padding, 1.0 + padding
                    got = self.gdn_cls._forward_input_proj(gdn, x)
                    self.assertEqual([y.shape[1] for y in got], [16384, 96])
                    self.assertIs(got[0]._base, got[1]._base)
                    self.assertEqual(got[0]._base.shape, (m, 16640))
                    for actual, reference in zip(got, expected):
                        self.assertTrue(torch.equal(actual, reference))

    def test_monokernel_keeps_the_width_it_reads(self):
        """The AMD monokernel launches on the packed weight in place and takes 16384 + 96
        columns at 16512 only: with it no 256-column padding, and the same outputs."""
        from aiter.jit.utils.chip_info import get_cu_num

        from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables

        if not self.module._is_gfx1250 or get_cu_num() != 256:
            self.skipTest("the rows are tuned for gfx1250 with 256 CUs")
        install_aiter_tuned_tables()
        packed = {}
        for monokernel, width in ((True, 16512), (False, 16640)):
            torch.manual_seed(0)
            gdn = self.make_gdn(
                1,
                model_type="qwen4_exp_text",
                widths=(16384, 96),
                columns=2560,
                monokernel=monokernel,
            )
            self.assertEqual(gdn._fused_in_proj_weight.shape, (width, 2560))
            self.assertEqual(gdn._fused_in_proj_scale.shape, (width, 1))
            packed[monokernel] = gdn
        for name in ("_fused_in_proj_weight", "_fused_in_proj_scale"):
            on, off = (getattr(packed[key], name) for key in (True, False))
            self.assertTrue(torch.equal(on.float(), off[:16512].float()))
        for m in (1, 4, 48, 256, 400, 768, 1025):
            with self.subTest(tokens=m):
                x = torch.randn(m, 2560, device="cuda", dtype=torch.bfloat16)
                on, off = (
                    self.gdn_cls._forward_input_proj(packed[key], x)
                    for key in (True, False)
                )
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(on, off)))

    def test_replaced_parameters_disable_cached_projection(self):
        gdn = self.make_gdn(self.tp_sizes[-1])
        gdn.in_proj_ba.weight = torch.nn.Parameter(
            gdn.in_proj_ba.weight.clone(), requires_grad=False
        )
        self.assertFalse(gdn._fused_fp8_in_proj_sources_valid())
        x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
        got = self.gdn_cls._forward_input_proj(gdn, x)
        expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(got, expected)))

    def test_pipeline_parallel_keeps_original_projections(self):
        gdn = self.make_gdn(self.tp_sizes[-1], pp_size=2)
        self.assertIsNone(gdn._fused_in_proj_weight)

    def test_fp8_packing_model_types(self):
        for model_type, supported in (
            ("qwen3_5_text", True),
            ("qwen3_5_moe_text", True),
            ("qwen4_exp_text", True),
            ("other_text_model", False),
        ):
            with self.subTest(model_type=model_type):
                gdn = self.make_gdn(self.tp_sizes[-1], model_type=model_type)
                self.assertEqual(gdn._fused_in_proj_weight is not None, supported)
                self.assertEqual(gdn._fused_in_proj_scale is not None, supported)
                self.assertEqual(hasattr(gdn, "_derived_weight_cache_error"), supported)

    def test_finalize_before_weight_processing_keeps_projections(self):
        # qwen4_exp calls finalize from load_weights, before Quark registers
        # input_scale and transposes the weights; the capture hook packs later.
        for model_type in ("qwen3_5_moe_text", "qwen4_exp_text"):
            with self.subTest(model_type=model_type):
                gdn = self.make_gdn(
                    self.tp_sizes[-1], model_type=model_type, processed=False
                )
                self.assertFalse(hasattr(gdn.in_proj_qkvz, "input_scale"))
                self.assertIsNone(gdn._fused_in_proj_weight)
                self.assertIsNone(gdn._fused_in_proj_scale)


if __name__ == "__main__":
    unittest.main()
