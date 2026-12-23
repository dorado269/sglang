"""Correctness coverage for Qwen4 PLE short convolution."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba import qwen4_short_conv
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    fused_mamba_state_scatter_with_mask,
)
from sglang.kernels.ops.mamba.qwen4_short_conv import (
    can_fuse_qwen4_varlen_conv,
    fused_qwen4_varlen_conv,
)
from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    set_tc_piecewise_forward_context,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import qwen4_exp
from sglang.srt.models.qwen4_exp import _use_qwen4_varlen_prefill
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")

requires_cuda = unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")


def _metadata(lengths, state_indices):
    lengths_tensor = torch.tensor(lengths, device="cuda", dtype=torch.long)
    query_start_loc = torch.cat([lengths_tensor.new_zeros(1), lengths_tensor.cumsum(0)])
    req_indices = torch.repeat_interleave(
        torch.arange(len(lengths), device="cuda"), lengths_tensor
    )
    token_offsets = (
        torch.arange(sum(lengths), device="cuda") - query_start_loc[req_indices]
    )
    return (
        query_start_loc,
        req_indices,
        token_offsets,
        torch.tensor(state_indices, device="cuda", dtype=torch.long),
    )


def _inputs(
    tokens,
    channels,
    slots,
    kernel_size,
    dilation,
    seed,
    *,
    state_dtype=torch.bfloat16,
):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    state_len = (kernel_size - 1) * dilation
    x = torch.randn(
        (tokens, channels),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight = torch.randn(
        (channels, 1, kernel_size),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    state = torch.randn(
        (slots, channels, state_len),
        device="cuda",
        dtype=state_dtype,
        generator=generator,
    )
    return x, weight, state


def _reference(x, weight, state, query_start_loc, state_indices, dilation):
    output = torch.empty_like(x)
    next_state = state.clone()
    state_len = state.shape[2]
    for req, slot in enumerate(state_indices.tolist()):
        start = int(query_start_loc[req])
        end = int(query_start_loc[req + 1])
        if start == end:
            continue
        conv_input = torch.cat(
            [state[slot].to(x.dtype), x[start:end].T], dim=1
        ).unsqueeze(0)
        conv = F.conv1d(
            conv_input.float(),
            weight.float(),
            dilation=dilation,
            groups=x.shape[1],
        ).to(x.dtype)
        output[start:end] = conv.squeeze(0).T
        if slot != 0:
            next_state[slot] = conv_input[0, :, end - start : end - start + state_len]
    return output, next_state


@requires_cuda
class TestQwen4ShortConv(CustomTestCase):
    def test_fused_verify_commits_expected_windows(self):
        width, channels, history = 3, 8, 2
        pool_size = 6
        x = torch.arange(
            1, 3 * width * channels + 1, device="cuda", dtype=torch.bfloat16
        ).reshape(3 * width, channels)
        state_slots = torch.tensor([3, 5, 0], device="cuda")
        # Row 0 is reserved; the maximum request row must remain live.
        request_rows = torch.tensor([4, pool_size, 0], device="cuda")
        accepted = torch.tensor([1, 2, -1], device="cuda")
        lengths = torch.tensor([width, width, 0], device="cuda")
        cache_locs = torch.arange(1, x.shape[0] + 1, device=x.device)
        cache_locs[-width:] = 0
        mode = ForwardMode.TARGET_VERIFY
        forward_batch = SimpleNamespace(
            _original_forward_mode=None,
            forward_mode=mode,
            req_pool_indices=request_rows,
            tbo_parent_token_range=None,
            spec_algorithm=None,
            spec_info=SimpleNamespace(topk=1, draft_token_num=width),
            global_num_token_non_padded_cpu=None,
            extend_seq_lens_cpu=None,
            out_cache_loc=cache_locs,
        )
        layer = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
        torch.nn.Module.__init__(layer)
        layer.layer_id = 0
        layer.hidden_size = channels
        layer.hc_count = 1
        layer._prefetch_state = None
        layer.ple_embedding = Mock(return_value=2 * x, enable_ple_fusion=True)
        layer.key_proj = layer.value_proj = lambda value: (value, None)
        layer.norm_key = layer.norm_query = layer.norm_conv = torch.nn.Identity()
        layer.short_conv_dilation = 1
        layer.conv1d = SimpleNamespace(weight=x.new_ones((channels, 1, history + 1)))
        layer._short_conv = Mock(side_effect=AssertionError("expected fused verify"))

        state = x.new_zeros((pool_size + 1, channels, history))
        windows = x.new_zeros((pool_size + 1, width, channels, history))
        view = SimpleNamespace(
            layer_cache=lambda _: state,
            layer_intermediate_cache=lambda _: windows,
        )
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=view, view_layer_id=0)
        )
        expected = state.clone()
        expected[3] = x[:2].T
        expected[5] = x[width + 1 : 2 * width].T

        for pp_spec in (False, True):
            for graph_padding in (False, True):
                with (
                    self.subTest(pp_spec=pp_spec, graph_padding=graph_padding),
                    qwen4_exp.envs.SGLANG_ENABLE_PP_SPEC.override(pp_spec),
                    patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
                    patch.object(
                        qwen4_exp,
                        "get_token_to_kv_pool",
                        return_value=SimpleNamespace(layer_router=router),
                    ),
                    patch.object(
                        qwen4_exp,
                        "get_req_to_token_pool",
                        return_value=SimpleNamespace(size=pool_size),
                    ),
                    patch.object(
                        qwen4_exp,
                        "get_attn_backend",
                        return_value=SimpleNamespace(
                            forward_state_slots=lambda *_: SimpleNamespace(
                                working=state_slots
                            )
                        ),
                    ),
                ):
                    forward_batch.extend_seq_lens = None if graph_padding else lengths
                    batch = qwen4_exp._prepare_ple_batch(
                        x.new_zeros(x.shape[0], dtype=torch.long),
                        forward_batch,
                        ngram_size=None,
                        ngram_eos_token_id=None,
                    )
                    windows.zero_()
                    layer(torch.zeros_like(x), forward_batch, batch)
                    committed = state.clone().unsqueeze(0)
                    fused_mamba_state_scatter_with_mask(
                        committed,
                        windows.unsqueeze(0),
                        state_slots,
                        accepted,
                        request_rows if pp_spec else None,
                    )
                    torch.testing.assert_close(committed[0], expected, atol=0, rtol=0)

    def test_packed_varlen_matches_padded_reference(self):
        lengths = [1, 2, 8, 9, 10, 33, 0]
        state_indices = [7, 2, 9, 4, 11, 6, 0]
        x, weight, initial_state = _inputs(
            sum(lengths), 257, 12, kernel_size=3, dilation=4, seed=1
        )
        query_start_loc, req_indices, token_offsets, state_indices_tensor = _metadata(
            lengths, state_indices
        )
        expected, expected_state = _reference(
            x,
            weight,
            initial_state,
            query_start_loc,
            state_indices_tensor,
            dilation=4,
        )
        actual_state = initial_state.clone()
        actual = fused_qwen4_varlen_conv(
            x,
            weight,
            actual_state,
            state_indices_tensor,
            query_start_loc,
            req_indices,
            token_offsets,
            dilation=4,
        )

        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(torch.equal(actual_state, expected_state))

    def test_writeback_updates_main_and_track_boundaries(self):
        lengths = [12]
        x, weight, initial_state = _inputs(
            12, 129, 10, kernel_size=3, dilation=4, seed=2
        )
        query_start_loc, req_indices, token_offsets, state_indices = _metadata(
            lengths, [3]
        )
        track_indices = torch.tensor([8], device="cuda", dtype=torch.long)
        track_offsets = torch.tensor([5], device="cuda", dtype=torch.long)
        actual_state = initial_state.clone()
        fused_qwen4_varlen_conv(
            x,
            weight,
            actual_state,
            state_indices,
            query_start_loc,
            req_indices,
            token_offsets,
            dilation=4,
            track_indices=track_indices,
            track_offsets=track_offsets,
        )

        full_input = torch.cat([initial_state[3], x.T], dim=1)
        torch.testing.assert_close(actual_state[3], full_input[:, 12:20])
        torch.testing.assert_close(actual_state[8], full_input[:, 5:13])

    def test_chunked_writeback_matches_one_shot(self):
        x, weight, initial_state = _inputs(
            12, 129, 8, kernel_size=3, dilation=4, seed=3
        )
        one_state = initial_state.clone()
        one_meta = _metadata([12], [5])
        one_output = fused_qwen4_varlen_conv(
            x, weight, one_state, one_meta[3], *one_meta[:3], dilation=4
        )

        chunk_state = initial_state.clone()
        outputs = []
        for chunk in (x[:5], x[5:]):
            meta = _metadata([chunk.shape[0]], [5])
            outputs.append(
                fused_qwen4_varlen_conv(
                    chunk, weight, chunk_state, meta[3], *meta[:3], dilation=4
                )
            )

        torch.testing.assert_close(
            torch.cat(outputs).float(), one_output.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(torch.equal(chunk_state, one_state))

    def test_writeback_skips_empty_rows_and_dummy_slot_zero(self):
        x, weight, initial_state = _inputs(2, 65, 8, kernel_size=3, dilation=4, seed=4)
        meta = _metadata([2, 0, 0], [0, 4, 5])
        track_indices = torch.tensor([0, 6, 7], device="cuda", dtype=torch.long)
        track_offsets = torch.tensor([1, 0, 0], device="cuda", dtype=torch.long)
        actual_state = initial_state.clone()
        fused_qwen4_varlen_conv(
            x,
            weight,
            actual_state,
            meta[3],
            *meta[:3],
            dilation=4,
            track_indices=track_indices,
            track_offsets=track_offsets,
        )
        self.assertTrue(torch.equal(actual_state, initial_state))

    def test_fp32_state_matches_bf16_materialization_of_padded_path(self):
        lengths = [1, 5]
        x, weight, initial_state = _inputs(
            sum(lengths),
            65,
            6,
            kernel_size=3,
            dilation=4,
            seed=6,
            state_dtype=torch.float32,
        )
        # Make loss at the old path's FP32 -> BF16 boundary deterministic.
        initial_state.add_(0.00390625)
        meta = _metadata(lengths, [2, 5])
        expected, expected_state = _reference(
            x, weight, initial_state, meta[0], meta[3], dilation=4
        )
        actual_state = initial_state.clone()
        actual = fused_qwen4_varlen_conv(
            x, weight, actual_state, meta[3], *meta[:3], dilation=4
        )

        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=0.02, atol=0.05
        )
        self.assertTrue(torch.equal(actual_state, expected_state))

    def test_metadata_requires_int64_and_same_cuda_device(self):
        x, weight, state = _inputs(3, 65, 5, kernel_size=3, dilation=4, seed=7)
        metadata = _metadata([1, 2], [2, 4])
        args = [x, weight, state, metadata[3], *metadata[:3], 4]

        for index in range(3, 7):
            invalid = list(args)
            invalid[index] = invalid[index].to(dtype=torch.int32)
            self.assertFalse(can_fuse_qwen4_varlen_conv(*invalid))

        invalid = list(args)
        invalid[1] = invalid[1].cpu()
        self.assertFalse(can_fuse_qwen4_varlen_conv(*invalid))
        if torch.cuda.device_count() > 1:
            invalid = list(args)
            invalid[1] = invalid[1].to("cuda:1")
            self.assertFalse(can_fuse_qwen4_varlen_conv(*invalid))

    def test_dispatch_is_limited_to_ordinary_bf16_prefill(self):
        x, weight, state = _inputs(3, 65, 5, kernel_size=3, dilation=4, seed=5)
        metadata = _metadata([1, 2], [2, 4])
        kernel_args = (x, weight, state, metadata[3], *metadata[:3], 4)
        dispatch_args = (
            x,
            weight,
            state,
            metadata[3],
            metadata[1],
            metadata[2],
            4,
        )
        self.assertTrue(can_fuse_qwen4_varlen_conv(*kernel_args))
        for mode in (
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            self.assertTrue(
                _use_qwen4_varlen_prefill(mode, metadata[0], *dispatch_args)
            )
        self.assertFalse(
            _use_qwen4_varlen_prefill(
                ForwardMode.TARGET_VERIFY, metadata[0], *dispatch_args
            )
        )
        self.assertFalse(
            can_fuse_qwen4_varlen_conv(
                x.float(), weight, state, metadata[3], *metadata[:3], 4
            )
        )
        with patch.object(
            qwen4_exp.envs.SGLANG_ENABLE_QWEN4_PLE_FUSION,
            "get",
            return_value=False,
        ):
            self.assertFalse(
                _use_qwen4_varlen_prefill(
                    ForwardMode.EXTEND, metadata[0], *dispatch_args
                )
            )
        with (
            patch.object(qwen4_exp, "is_cuda", return_value=False, create=True),
            patch.object(qwen4_exp, "is_gfx1250_supported", return_value=False),
        ):
            self.assertFalse(
                _use_qwen4_varlen_prefill(
                    ForwardMode.EXTEND, metadata[0], *dispatch_args
                )
            )


# Qwen3.8-Flash-Next's PLE: four 2560-wide streams, a 4-wide kernel, 3-grams.
HC, HIDDEN, KERNEL, NGRAM = 4, 2560, 4, 3
CHANNELS, STATE_LEN = HC * HIDDEN, (KERNEL - 1) * NGRAM
BUCKET = 16384


@requires_cuda
class TestQwen4PrefillConvAtModelSize(CustomTestCase):
    def _native(self, x, weight, state, meta):
        """The padded path of Qwen4ExpPLELayer._short_conv."""
        query_start_loc, req_indices, token_offsets, slots = meta
        lengths = query_start_loc.diff()
        padded = x.new_zeros((len(lengths), int(lengths.max()), CHANNELS))
        padded[req_indices, token_offsets] = x
        conv_input = torch.cat([state[slots], padded.transpose(1, 2)], dim=-1)
        output = qwen4_exp._short_conv1d(conv_input, weight, NGRAM).transpose(1, 2)
        return output[req_indices, token_offsets]

    def test_error_is_not_above_the_padded_path(self):
        for lengths in ([BUCKET], [9000, 7, 7377], [2048], [300, 1, 5]):
            with self.subTest(lengths=lengths):
                x, weight, state = _inputs(
                    sum(lengths), CHANNELS, 8, KERNEL, NGRAM, seed=1
                )
                meta = _metadata(lengths, list(range(1, len(lengths) + 1)))
                native = self._native(x, weight, state, meta)
                fused_state = state.clone()
                fused = fused_qwen4_varlen_conv(
                    x, weight, fused_state, meta[3], *meta[:3], dilation=NGRAM
                )
                start = 0
                for slot, length in enumerate(lengths, start=1):
                    rows = slice(start, start + length)
                    window = torch.cat([state[slot], x[rows].T], dim=1)
                    self.assertTrue(
                        torch.equal(fused_state[slot], window[:, -STATE_LEN:])
                    )
                    # Every 16th channel: FP64 over all of them needs too much memory.
                    taps = window[::16].double().unfold(1, STATE_LEN + 1, 1)
                    taps = taps[..., ::NGRAM]
                    exact = (taps * weight[::16].double()).sum(-1).T
                    fused_error, native_error = (
                        float((t[rows, ::16].double() - exact).norm() / exact.norm())
                        for t in (fused, native)
                    )
                    self.assertLessEqual(fused_error, 1.01 * native_error)
                    start += length

    def _layer(self, embeddings, weight):
        layer = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
        torch.nn.Module.__init__(layer)
        layer.layer_id, layer.hidden_size, layer.hc_count = 2, HIDDEN, HC
        layer.conv_channels, layer.short_conv_dilation = CHANNELS, NGRAM
        layer.short_conv_state_len = STATE_LEN
        layer._prefetch_state = None
        layer.ple_embedding = lambda batch, _: embeddings[: batch.processed_tokens]
        layer.ple_embedding.enable_ple_fusion = True
        layer.key_proj = lambda value: (value.repeat(1, HC), None)
        layer.value_proj = lambda value: (value.flip(1), None)
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            norm = qwen4_exp.Qwen4ExpPLEGroupedNorm(CHANNELS, group_size=HIDDEN)
        layer.norm_key = layer.norm_query = layer.norm_conv = norm
        layer.conv1d = SimpleNamespace(weight=weight)
        return layer

    def test_padded_bucket_in_a_breakable_graph(self):
        """The model's prefill: a live layout inside a padded bucket, the PLE batch and
        layer as graph breaks, one request's checkpoint slot tracked."""
        generator = torch.Generator(device="cuda").manual_seed(0)
        hidden, embeddings = (
            torch.randn(
                (BUCKET, width),
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
            for width in (CHANNELS, HIDDEN)
        )
        _, weight, _ = _inputs(1, CHANNELS, 1, KERNEL, NGRAM, seed=2)
        layer = self._layer(embeddings, weight)
        conv = ShortConvPool(
            size=8,
            state_shape=(CHANNELS, STATE_LEN),
            layer_ids=[2],
            dtype=torch.bfloat16,
            device="cuda",
        )
        ngram = NGramPool(size=8, context_len=NGRAM - 1, eos_token_id=17, device="cuda")
        state = conv.layer_cache(2)
        initial = torch.randn_like(state)
        initial[0] = 0

        def long(*values):
            return torch.tensor(values, device="cuda", dtype=torch.long)

        def forward_batch(lengths):
            live = sum(lengths)
            fb = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=len(lengths),
                input_ids=torch.arange(BUCKET, device="cuda") % 100 + 20,
                req_pool_indices=long(1, 2, 3),
                seq_lens=long(*lengths),
                seq_lens_sum=live,
                out_cache_loc=torch.arange(1, BUCKET + 1, device="cuda"),
                extend_seq_lens=long(*lengths).int(),
            )
            fb.extend_seq_lens_cpu = list(lengths)
            fb.global_num_token_non_padded_cpu = live
            fb.mamba_track_indices = long(6, 7, 7)
            fb.mamba_track_mask = torch.tensor([True, False, False], device="cuda")
            return fb

        backend = SimpleNamespace(
            forward_state_slots=lambda *_: SimpleNamespace(working=long(3, 5, 1)),
            linear_attn_backend=SimpleNamespace(state_tracking_indices=long(6, 7, 7)),
        )
        router = SimpleNamespace(
            read=lambda *_: SimpleNamespace(view=conv, view_layer_id=2),
            part_view=lambda _: ngram,
            wait_for_part=lambda _: None,
        )

        def forward():
            holder = qwen4_exp._BreakablePLEBatch()
            qwen4_exp._breakable_prepare_ple_batch(
                input_ids=input_ids,
                ngram_size=NGRAM,
                ngram_eos_token_id=17,
                holder=holder,
            )
            residual = hidden * 1
            output = torch.empty_like(residual)
            qwen4_exp._breakable_ple_forward(
                ple=layer, hidden_states=residual, batch=holder, output=output
            )
            return output + 1

        def run(lengths, step):
            state.copy_(initial)
            fb = forward_batch(lengths)
            input_ids.copy_(fb.input_ids)
            with (
                set_tc_piecewise_forward_context(fb, [], None, [], []),
                patch.object(
                    ForwardBatch,
                    "mamba_track_aligned_lens",
                    return_value=long(4096, -1, -1),
                ),
            ):
                out = step()
            return out, state.clone()

        input_ids = torch.zeros(BUCKET, device="cuda", dtype=torch.long)
        graph = BreakableCUDAGraph()

        def capture():
            # A capture may not run on the default stream; replays may.
            with BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()):
                return forward()

        with (
            torch.no_grad(),
            patch.object(
                qwen4_exp,
                "get_token_to_kv_pool",
                return_value=SimpleNamespace(layer_router=router),
            ),
            patch.object(qwen4_exp, "get_req_to_token_pool", return_value=Mock()),
            patch.object(qwen4_exp, "get_attn_backend", return_value=backend),
            patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
            patch.object(
                qwen4_short_conv,
                "fused_qwen4_varlen_conv",
                wraps=fused_qwen4_varlen_conv,
            ) as fused,
        ):
            run([BUCKET - 20, 10, 10], forward)
            captured, _ = run([BUCKET - 20, 10, 10], capture)
            fused.reset_mock()
            for lengths in ([BUCKET - 20, 10, 10], [9000, 5, 5996]):
                with self.subTest(lengths=lengths):
                    _, fused_state = run(lengths, graph.replay)
                    fused.assert_called_once()
                    fused.reset_mock()
                    got = captured.clone()
                    with qwen4_exp.envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.override(False):
                        want, padded_state = run(lengths, forward)
                    fused.assert_not_called()
                    torch.testing.assert_close(got, want, rtol=0.02, atol=0.05)
                    # Slot 0 is the padding slot; only the padded path writes it.
                    self.assertTrue(torch.equal(fused_state[1:], padded_state[1:]))
                    self.assertFalse(torch.equal(fused_state[6], initial[6]))
                    self.assertTrue(torch.equal(fused_state[7], initial[7]))


if __name__ == "__main__":
    unittest.main()
