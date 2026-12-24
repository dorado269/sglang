"""The fused GDN chunk prefill on gfx1250 (Gfx1250GDNKernel) against the stock kernels
each of its stages replaces, against the Triton extend and an fp64 recurrence as a whole,
and the calls and Triton builds it must leave to the Triton extend.

Every stage is bitwise equal to the stock kernels, with the output pinned to
chunk_fwd_kernel_o (the Triton extend's output kernel before the grouped one, which adds
in a different order); the extend must also be as close to fp64 as the Triton extend's
current default.
"""

import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla import chunk_o
from sglang.kernels.ops.attention.fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from sglang.kernels.ops.attention.fla.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.fla.kda import chunk_kda
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.utils import gfx1250_kernels
from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

if is_gfx1250_supported():
    from triton.experimental.gluon import language as gl

    from sglang.kernels.ops.attention.fla import (
        chunk_delta_h_gfx1250,
        chunk_fwd_gfx1250,
        chunk_o_gfx1250,
        wy_fast_gfx1250,
    )
    from sglang.srt.layers.attention.linear.kernels import (
        gdn_gfx1250,
        gdn_gfx1250_gluon,
    )

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

HK, HV, D, BT = 16, 48, 128, 64
SHORT = (64, 65, 100, 1000, 1024, (1, 63, 64, 65, 200, 1000))
# at least 128 chunks
LONG = (8192, (1, 63, 64, 65, 200, 1000, 7000))


def _inputs(lens, seed=0, hv=HV, hk=HK, pool_dtype=torch.float32):
    """Packed-projection views for sequences of `lens` tokens, a state pool with a spare
    slot 0 and the sequences' slots in reverse order, and the gate parameters."""
    lens = (lens,) if isinstance(lens, int) else lens
    torch.manual_seed(seed)
    T = sum(lens)
    # Up to 1024 tokens q / k / v / b / a are views of one packed input projection row
    # [q | k | v | z | b | a | padding] per token, 16512 wide for 48 / 16 heads.
    width = -(-((2 * hk + 2 * hv) * D + 2 * hv) // 128) * 128
    packed = torch.randn(T, width, device="cuda").to(torch.bfloat16)
    q, k, v = (
        packed[:, lo : lo + heads * D].view(1, T, heads, D)
        for lo, heads in ((0, hk), (hk * D, hk), (2 * hk * D, hv))
    )
    ba = 2 * hk * D + 2 * hv * D
    return SimpleNamespace(
        q=q,
        k=k,
        v=v,
        b=packed[:, ba : ba + hv],
        a=packed[:, ba + hv : ba + 2 * hv],
        A_log=torch.empty(hv, device="cuda").uniform_(1, 16).log(),
        dt_bias=(torch.randn(hv, device="cuda") * 0.5).to(torch.bfloat16),
        pool=(torch.randn(len(lens) + 1, hv, D, D, device="cuda") * 0.1).to(pool_dtype),
        idx=torch.arange(len(lens), 0, -1, device="cuda"),
        cu=torch.tensor([0, *lens], device="cuda").cumsum(0).to(torch.int32),
        lens=lens,
    )


def _gates(x):
    return dict(A_log=x.A_log, a=x.a, b=x.b, dt_bias=x.dt_bias)


def _pinned_output_kernel():
    return patch.object(chunk_o, "_use_grouped_three_head", lambda *a, **kw: False)


@contextlib.contextmanager
def _triton_without_cdna5():
    """The kernel modules that import Gluon's cdna5 cannot be imported."""
    modules = (
        chunk_delta_h_gfx1250,
        chunk_fwd_gfx1250,
        chunk_o_gfx1250,
        wy_fast_gfx1250,
    )
    gfx1250_kernels.cache_clear()
    try:
        with patch.dict(sys.modules, {module.__name__: None for module in modules}):
            for module in modules:
                assert gfx1250_kernels(module.__name__.rpartition(".")[2]) is None
            yield
    finally:
        gfx1250_kernels.cache_clear()


def _error(got, want):
    return float((got.double() - want).norm() / want.norm())


def _fp64_extend(x):
    """Output [T, HV, D] and final states of the gated delta rule, token by token."""
    g = -x.A_log.double().exp() * F.softplus(x.a.double() + x.dt_bias.double())
    beta = x.b.double().sigmoid()
    q, k = (
        (y / (y.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(
            HV // HK, dim=1
        )
        for y in (x.q[0].double(), x.k[0].double())
    )
    v = x.v[0].double()
    o = torch.empty(v.shape, dtype=torch.float64, device="cuda")
    states = x.pool.double()
    for n, slot in enumerate(x.idx.tolist()):
        S = states[slot]
        for t in range(int(x.cu[n]), int(x.cu[n + 1])):
            S = S * g[t].exp()[:, None, None]
            delta = beta[t][:, None] * (v[t] - (S @ k[t][:, :, None])[..., 0])
            S = S + delta[:, :, None] * k[t][:, None, :]
            o[t] = (S @ q[t][:, :, None])[..., 0] * D**-0.5
        states[slot] = S
    return o, states


@unittest.skipUnless(is_gfx1250_supported(), "the fused GDN prefill is gfx1250 only")
class TestGfx1250GDNPrefill(CustomTestCase):
    def test_stages_match_the_stock_kernels(self):
        for lens in ((100,), (1, 63, 64, 65, 200), (64,) * 128 + (65,)):
            with self.subTest(sequences=len(lens)):
                x = _inputs(lens)
                ci = prepare_chunk_indices(x.cu, BT)
                g, beta = gdn_gfx1250.gdn_gate_cumsum(
                    **_gates(x), cu_seqlens=x.cu, chunk_indices=ci
                )
                q, k, A_qk = gdn_gfx1250.qk_l2norm_gated_qk(x.q, x.k, g, x.cu, ci)
                g0, beta0 = fused_gdn_gating(x.A_log, x.a, x.b, x.dt_bias)
                g0 = chunk_local_cumsum(
                    g0, chunk_size=BT, cu_seqlens=x.cu, chunk_indices=ci
                )
                self.assertTrue(torch.equal(g, g0))
                self.assertTrue(torch.equal(beta, beta0))
                self.assertTrue(torch.equal(q, l2norm_fwd(x.q)))
                self.assertTrue(torch.equal(k, l2norm_fwd(x.k)))

                w, u = gdn_gfx1250.chunk_gdn_kkt_w_u(k, x.v, g, beta, x.cu, ci)
                w0, u0, _ = chunk_gated_delta_rule_fwd_intra(
                    k=k, v=x.v, g=g, beta=beta, cu_seqlens=x.cu, chunk_indices=ci
                )
                self.assertTrue(torch.equal(w, w0))
                self.assertTrue(torch.equal(u, u0))

                state0 = x.pool.clone()
                h0, v_new = chunk_gated_delta_rule_fwd_h(
                    k=k,
                    w=w,
                    u=u,
                    g=g,
                    initial_state=state0,
                    initial_state_indices=x.idx,
                    cu_seqlens=x.cu,
                    chunk_indices=ci,
                )
                with _pinned_output_kernel():
                    o0 = chunk_o.chunk_fwd_o(
                        q=q, k=k, v=v_new, h=h0, g=g, scale=D**-0.5, cu_seqlens=x.cu
                    )
                # Repeats: a missing barrier in the h + o kernel's tile ring shows up
                # as run-to-run differences.
                for _ in range(3):
                    state = x.pool.clone()
                    o, h = gdn_gfx1250_gluon.chunk_gdn_h_o(
                        q, k, w, u, g, A_qk, D**-0.5, state, x.idx, x.cu, ci,
                        inplace_update=True,
                        chunk_offsets=prepare_chunk_offsets(x.cu, BT),
                    )  # fmt: skip
                    self.assertTrue(torch.equal(o, o0))
                    self.assertTrue(torch.equal(h, h0))
                    self.assertTrue(torch.equal(state, state0))

    def test_extend_on_packed_views_matches_the_triton_extend(self):
        calls = []
        fused = gdn_gfx1250.chunk_gated_delta_rule_gfx1250

        def spy(*args, **kwargs):
            calls.append(1)
            return fused(*args, **kwargs)

        # (lens, options); the fp64 check runs on the default options only
        cases = [(lens, {}) for lens in SHORT + LONG] + [
            ((1, 63, 64, 65, 200), dict(save_h=True)),
            # TP2 heads, a bf16 pool, a padding (-1) slot, a zero-length last sequence,
            # no output buffer
            (
                (300, 129, 0),
                dict(
                    hv=24,
                    hk=8,
                    pool_dtype=torch.bfloat16,
                    padding_slot=True,
                    save_h=True,
                    no_output=True,
                ),
            ),
            ((65, 100), dict(inplace_update=False)),
        ]
        for lens, opts in cases:
            with self.subTest(lens=lens, **opts):
                x = _inputs(
                    lens,
                    **{n: opts[n] for n in ("hv", "hk", "pool_dtype") if n in opts},
                )
                if opts.get("padding_slot"):
                    x.idx[0] = -1
                save_h = opts.get("save_h", False)
                inplace_update = opts.get("inplace_update", True)
                out = None
                if not opts.get("no_output"):
                    out = torch.empty(x.v.shape, dtype=torch.bfloat16, device="cuda")
                state = x.pool.clone()
                with patch.object(gdn_gfx1250, "chunk_gated_delta_rule_gfx1250", spy):
                    o, _, h = gdn_gfx1250.Gfx1250GDNKernel().extend(
                        x.q,
                        x.k,
                        x.v,
                        None,
                        None,
                        ssm_states=state,
                        cache_indices=x.idx,
                        query_start_loc=x.cu,
                        inplace_update=inplace_update,
                        output=out,
                        needs_track_state=save_h,
                        **_gates(x),
                    )
                self.assertEqual(len(calls), 1)
                calls.clear()
                if out is not None:
                    self.assertEqual(o.data_ptr(), out.data_ptr())
                self.assertEqual(h is not None, save_h)
                self.assertTrue(torch.equal(state[0], x.pool[0]))
                if not inplace_update:
                    self.assertTrue(torch.equal(state, x.pool))

                def triton_extend():
                    stock_state = x.pool.clone()
                    o0, _, h0 = TritonGDNKernel().extend(
                        x.q,
                        x.k,
                        x.v,
                        *fused_gdn_gating(x.A_log, x.a, x.b, x.dt_bias),
                        ssm_states=stock_state,
                        cache_indices=x.idx,
                        query_start_loc=x.cu,
                        inplace_update=inplace_update,
                    )
                    return o0, stock_state, h0

                with _pinned_output_kernel():
                    o0, state0, h0 = triton_extend()
                self.assertTrue(torch.equal(o, o0))
                self.assertTrue(torch.equal(state, state0))
                if save_h:
                    self.assertTrue(torch.equal(h, h0))
                if opts:
                    continue

                o0, state0, _ = triton_extend()
                ref_o, ref_states = _fp64_extend(x)
                slots = x.idx.long()
                for name, got, stock, ref in (
                    ("output", o[0], o0[0], ref_o),
                    ("state", state[slots], state0[slots], ref_states[slots]),
                ):
                    stock_error = _error(stock, ref)
                    self.assertLess(stock_error, 2e-2, name)
                    self.assertLess(_error(got, ref), 1.05 * stock_error, name)

    def test_backend_call_launches_the_gfx1250_kernels(self):
        """GDNAttnBackend.forward_extend's call, eager and captured: packed projection
        views, fused_gdn_gating's fp32 beta and a bf16 pool. A kernel whose conditions
        stop covering that call falls back silently and correctly; here it fails."""
        kernels = (
            chunk_fwd_gfx1250,
            wy_fast_gfx1250,
            chunk_delta_h_gfx1250,
            chunk_o_gfx1250,
        )
        triton = LinearAttnKernelBackend.TRITON
        dispatcher = GDNKernelDispatcher(
            triton, triton, triton, ssm_state_dtype=torch.bfloat16
        )
        # The eager call splits its steps from _SPLIT_MIN_CHUNKS chunks on.
        for lens, eager_launches in ((6000, 1), ((3000, 65, 3000), 1), ((700, 65), 0)):
            x = _inputs(lens, pool_dtype=torch.bfloat16)
            checkpoints = dict(
                state_checkpoint_cu_starts=None,
                num_state_checkpoints=0,
                state_checkpoint_every_n_tokens=0,
            )
            eager = dict(
                g=None,
                beta=None,
                output=None,
                prefill_metadata=None,
                layer_id=0,
                extend_prefix_lens=torch.ones(len(x.lens), device="cuda"),
                track_state=None,
                needs_track_state=False,
                track_chunk_idx=None,
                **checkpoints,
                **_gates(x),
            )
            captured = dict(
                g=None,
                beta=None,
                output=None,
                chunk_indices=prepare_chunk_indices(x.cu, BT),
                chunk_offsets=prepare_chunk_offsets(x.cu, BT),
                track_state=None,
                needs_track_state=True,
                track_chunk_idx=None,
                **_gates(x),
            )
            results = []
            for name, call, expected in (
                ("eager", eager, eager_launches),
                ("captured", captured, 1),
            ):
                with self.subTest(lens=lens, call=name), contextlib.ExitStack() as es:
                    launches = [
                        es.enter_context(
                            patch.object(kernel, "launch", wraps=kernel.launch)
                        )
                        for kernel in kernels
                    ]
                    state = x.pool.clone()
                    o, _, _ = dispatcher.extend(
                        q=x.q,
                        k=x.k,
                        v=x.v,
                        ssm_states=state,
                        cache_indices=x.idx,
                        query_start_loc=x.cu,
                        **call,
                    )
                    counts = [launch.call_count for launch in launches]
                    self.assertEqual(counts, [expected] * len(kernels))
                    results.append((o, state))
            for got, want in zip(*results):
                self.assertTrue(torch.equal(got, want))

    def test_host_lengths_replace_the_device_read(self):
        """The backend builds the chunk tables from the lengths the host has. Reading the
        device ones instead makes the launch of a prefill wait for the step before it."""
        kernel = gdn_gfx1250.Gfx1250GDNKernel()
        # fused, split, below one chunk (the Triton extend), an empty last sequence
        for lens in ((700, 65), (6000, 1, 64), (1, 30), (300, 129, 0)):
            x = _inputs(lens)

            def extend(prefill_metadata):
                state = x.pool.clone()
                o, _, h = kernel.extend(
                    x.q,
                    x.k,
                    x.v,
                    None,
                    None,
                    ssm_states=state,
                    cache_indices=x.idx,
                    query_start_loc=x.cu,
                    prefill_metadata=prefill_metadata,
                    needs_track_state=True,
                    **_gates(x),
                )
                return o, state, h

            with self.subTest(lens=lens):
                want = extend(None)
                torch.cuda.set_sync_debug_mode("error")
                try:
                    tables = kernel.build_prefill_metadata(lens, cu_seqlens=x.cu)
                    got = extend(tables)
                finally:
                    torch.cuda.set_sync_debug_mode("default")
                for table, prepare in zip(
                    tables, (prepare_chunk_indices, prepare_chunk_offsets)
                ):
                    self.assertEqual(table.tolist(), prepare(x.cu, BT).tolist())
                # Lengths without the padding sequences of cu: the device read stays.
                self.assertIsNone(
                    kernel.build_prefill_metadata(lens[:-1], cu_seqlens=x.cu)
                )
                for a, b in zip(got, want):
                    self.assertTrue(torch.equal(a, b))

    def test_other_calls_take_the_triton_extend(self):
        """Bitwise the Triton extend with fused_gdn_gating's gates: a batch shorter than a
        chunk, the fp32 track snapshot."""

        def never(*args, **kwargs):
            raise AssertionError("took the fused chain")

        def extra_args(case, x):
            if case == "track snapshot":
                return dict(
                    track_state=torch.zeros_like(x.pool[: len(x.lens)]),
                    track_chunk_idx=torch.ones(
                        len(x.lens), dtype=torch.int32, device="cuda"
                    ),
                )
            return {}

        for case in ("short batch", "track snapshot"):
            with self.subTest(case):
                x = _inputs((1, 30) if case == "short batch" else (65, 100))
                g, beta = fused_gdn_gating(x.A_log, x.a, x.b, x.dt_bias)
                results = []
                for kernel, gates in (
                    (gdn_gfx1250.Gfx1250GDNKernel(), dict(g=None, beta=None)),
                    (TritonGDNKernel(), dict(g=g, beta=beta)),
                ):
                    state = x.pool.clone()
                    extra = extra_args(case, x)
                    with patch.object(
                        gdn_gfx1250, "chunk_gated_delta_rule_gfx1250", never
                    ):
                        o, _, _ = kernel.extend(
                            x.q,
                            x.k,
                            x.v,
                            **gates,
                            ssm_states=state,
                            cache_indices=x.idx,
                            query_start_loc=x.cu,
                            **_gates(x),
                            **extra,
                        )
                    results.append((o, state, extra.get("track_state")))
                for got, want in zip(*results):
                    self.assertTrue(got is None or torch.equal(got, want))

    def test_triton_without_the_tdm_api_keeps_the_triton_extend(self):
        def extend_kernel():
            backend = LinearAttnKernelBackend.TRITON
            return GDNKernelDispatcher(backend, backend, backend).extend_kernel

        self.assertIsInstance(extend_kernel(), gdn_gfx1250.Gfx1250GDNKernel)
        # no gfx1250 tensor-data-mover module, or one without async_load_fused
        for target, name in ((gl.amd, "gfx1250"), (gl.amd.gfx1250, "tdm")):
            with self.subTest(missing=name):
                with patch.object(target, name, SimpleNamespace()):
                    self.assertIs(type(extend_kernel()), TritonGDNKernel)

    def test_triton_without_cdna5_keeps_the_triton_kernels(self):
        """The same states bit for bit, and the same outputs up to the order in which the
        grouped Triton output kernel adds."""

        def fused(x, state):
            return gdn_gfx1250.Gfx1250GDNKernel().extend(
                x.q,
                x.k,
                x.v,
                g=None,
                beta=None,
                ssm_states=state,
                cache_indices=x.idx,
                query_start_loc=x.cu,
                **_gates(x),
            )[0]

        def triton(x, state):
            g, beta = fused_gdn_gating(x.A_log, x.a, x.b, x.dt_bias)
            return TritonGDNKernel().extend(
                x.q,
                x.k,
                x.v,
                g=g,
                beta=beta,
                ssm_states=state,
                cache_indices=x.idx,
                query_start_loc=x.cu,
            )[0]

        def kda(x, state):
            kda_state = state[:, :HK].contiguous()
            o = chunk_kda(
                q=x.q[:, :, :HK],
                k=x.k,
                v=x.v[:, :, :HK],
                g=-x.k.abs(),
                beta=x.b[None, :, :HK].sigmoid(),
                initial_state=kda_state,
                initial_state_indices=x.idx.to(torch.int32),
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=x.cu,
            )
            state[:, :HK] = kda_state
            return o

        for extend in (fused, triton, kda):
            for lens in ((65, 100), LONG[1]):
                with self.subTest(extend.__name__, tokens=sum(lens)):
                    x = _inputs(lens)
                    results = []
                    for hidden in (_triton_without_cdna5(), contextlib.nullcontext()):
                        state = x.pool.clone()
                        with hidden:
                            results.append((extend(x, state), state))
                    (got, got_state), (want, want_state) = results
                    self.assertFalse(torch.equal(want_state, x.pool))
                    self.assertTrue(torch.equal(got_state, want_state))
                    self.assertLess(_error(got, want.double()), 1e-5)


if __name__ == "__main__":
    unittest.main()
