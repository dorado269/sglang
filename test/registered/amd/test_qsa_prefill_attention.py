"""QSA prefill attention-layer kernels on gfx1250 against the kernels they
replace, bit for bit.

Sparse prefill attention over 256 query rows or more, behind a cached prefix or for
fresh prompts, runs a TDM-gather Gluon kernel whose online softmax takes the same
32-token blocks in the same order as ``_sparse_gqa_chunk_prefill`` at (BLOCK_N 32, 2
warps, 3 stages) and ``_sparse_gqa_prefill`` at (32, 1, 2), the gfx1250 tiles for those
batches. Checked directly on edge cases (early rows with -1
tails, two entries over one slot-table row, -1 holes, pool rows past 2**32
bytes) and through ``sparse_gqa_paged_prefill_triton``, where fewer rows and
unsupported layouts keep the Triton kernel.

The q / k Gemma RMSNorm + gate split runs 8 rows per CTA from 9216 q rows
(Gluon), against the one-row-per-CTA Triton kernel: the model's layout, partial
last CTAs, an odd token stride, and below its threshold.
"""

import contextlib
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import tlx_runtime
from sglang.srt.layers import qk_norm
from sglang.srt.layers.attention.qsa import sparse_attn
from sglang.srt.model_executor.runner import base_runner
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd")

Q_HEADS, KV_HEADS, HEAD_DIM, TOPK = 24, 2, 256, 2048
SCALE = HEAD_DIM**-0.5
TDM_TILE = (32, 2, 3)


def _gfx1250() -> bool:
    return torch.cuda.is_available() and is_hip() and is_gfx1250_supported()


def _bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _attention_case(entries, *, shared_row=False, holes=False, pool_offset=0, seed=0):
    """entries: [(prefix, rows)], each on a slot-table row of its own, or all on
    one (``shared_row``, as prefill context parallelism splits a request). Entry
    rows see prefix + 1 ... prefix + rows tokens of their row, up to TOPK of them
    in random order, then -1. Unused pool rows hold NaN, so a wrong row shows."""
    torch.manual_seed(seed)
    table_rows = 1 if shared_row else len(entries)
    lengths = [0] * table_rows
    for e, (prefix, rows) in enumerate(entries):
        lengths[e % table_rows] = max(lengths[e % table_rows], prefix + rows)
    used = sum(lengths)
    pool = pool_offset + 2 * used + 64
    k, v = (
        torch.empty(
            (pool, KV_HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda"
        )
        for _ in range(2)
    )
    perm = (torch.randperm(2 * used, device="cuda")[:used] + pool_offset).to(
        torch.int32
    )
    for x in (k, v):
        x.view(torch.uint8).fill_(0x7F)
        x[perm.long()] = (
            torch.randn((used, KV_HEADS, HEAD_DIM), device="cuda").mul(0.5).to(x.dtype)
        )
    table = torch.zeros((table_rows, max(lengths)), dtype=torch.int32, device="cuda")
    for t, start in enumerate([0, *torch.tensor(lengths).cumsum(0).tolist()[:-1]]):
        table[t, : lengths[t]] = perm[start : start + lengths[t]]

    visible = torch.cat([torch.arange(p + 1, p + r + 1) for p, r in entries]).cuda()
    span = int(visible.max())
    keys = torch.rand((visible.shape[0], span), device="cuda")
    keys.masked_fill_(torch.arange(span, device="cuda")[None] >= visible[:, None], 2)
    order = keys.topk(min(TOPK, span), dim=1, largest=False)
    indices = torch.where(order.values < 1, order.indices, -1)
    indices = F.pad(indices, (0, TOPK - indices.shape[1]), value=-1).to(torch.int32)
    if holes:
        indices.masked_fill_(torch.rand(indices.shape, device="cuda") < 0.1, -1)

    rows = torch.tensor([r for _, r in entries])
    entry = torch.repeat_interleave(torch.arange(len(entries)), rows).cuda()
    row_table = table[entry % table_rows]
    slots = torch.where(
        indices >= 0, row_table.gather(1, indices.clamp(min=0).long()), -1
    ).to(torch.int32)
    q = torch.randn((visible.shape[0], Q_HEADS, HEAD_DIM), device="cuda").mul(0.5)
    return dict(
        q=q.to(torch.bfloat16),
        k=k,
        v=v,
        table=table,
        indices=indices,
        slots=slots,
        cu_q=F.pad(rows.cumsum(0), (1, 0)).to(torch.int32).cuda(),
        kv_lens=torch.tensor([p + r for p, r in entries], dtype=torch.int32).cuda(),
        max_q=int(rows.max()),
    )


def _paged(c, **overrides):
    c = {**c, **overrides}
    return sparse_attn.sparse_gqa_paged_prefill_triton(
        c["q"],
        c["k"],
        c["v"],
        c["table"],
        c["indices"],
        c["cu_q"],
        c["kv_lens"],
        SCALE,
        max_q=c["max_q"],
    )


def _triton_at_tdm_tile(c, **overrides):
    with (
        patch.object(sparse_attn, "_use_sparse_prefill_tdm", return_value=False),
        patch.object(sparse_attn, "_get_best_config", return_value=TDM_TILE),
    ):
        return _paged(c, **overrides)


@unittest.skipUnless(
    _gfx1250() and sparse_attn._sparse_prefill_tdm_module() is not None,
    "the TDM sparse prefill kernel runs on gfx1250 with Gluon's cdna5 ops",
)
class TestQSASparsePrefillTDM(CustomTestCase):
    def test_edge_cases(self):
        from sglang.srt.layers.attention.qsa.sparse_prefill_tdm import (
            sparse_prefill_tdm,
            sparse_prefill_tdm_supported,
        )

        cases = {
            "early rows": dict(entries=[(0, 700)]),
            "two entries over one table row": dict(
                entries=[(5000, 500), (5500, 700)], shared_row=True
            ),
            "three requests": dict(entries=[(3000, 300), (0, 200), (9000, 400)]),
            "holes": dict(entries=[(12000, 512)], holes=True),
            "pool rows past 2**32 bytes": dict(
                entries=[(9000, 256)], pool_offset=8_500_000
            ),
        }
        for seed, (name, kwargs) in enumerate(cases.items()):
            with self.subTest(name):
                c = _attention_case(**kwargs, seed=seed)
                out = torch.full_like(c["q"], float("nan"))
                self.assertTrue(
                    sparse_prefill_tdm_supported(
                        c["q"], c["k"], c["v"], out, c["slots"]
                    )
                )
                got = sparse_prefill_tdm(
                    c["q"],
                    c["k"],
                    c["v"],
                    out,
                    c["slots"],
                    c["cu_q"],
                    c["kv_lens"],
                    SCALE,
                    max_q=c["max_q"],
                )
                want = _triton_at_tdm_tile(c)
                self.assertFalse(torch.isnan(got.float()).any().item())
                self.assertTrue(_bits_equal(got, want))
                del c, out, got, want

    def test_dispatch(self):
        from sglang.srt.layers.attention.qsa import sparse_prefill_tdm

        cases = {
            "1200 rows": (dict(entries=[(20000, 1200)]), {}, True),
            "two entries over one table row, int64 cu_q / kv_lens": (
                dict(entries=[(20000, 500), (20500, 700)], shared_row=True),
                {"cu_q": torch.int64, "kv_lens": torch.int64},
                True,
            ),
            "256 rows": (dict(entries=[(3000, 200), (0, 56)]), {}, True),
            "255 rows": (dict(entries=[(3000, 200), (0, 55)]), {}, False),
            "200 rows": (dict(entries=[(3000, 200)]), {}, False),
            "int64 slot table": (
                dict(entries=[(20000, 1200)]),
                {"table": torch.int64},
                False,
            ),
        }
        for seed, (name, (kwargs, casts, takes_tdm)) in enumerate(cases.items()):
            with self.subTest(name):
                c = _attention_case(**kwargs, seed=seed)
                c.update({key: c[key].to(dtype) for key, dtype in casts.items()})
                with patch.object(
                    sparse_prefill_tdm,
                    "sparse_prefill_tdm",
                    wraps=sparse_prefill_tdm.sparse_prefill_tdm,
                ) as spy:
                    got = _paged(c)
                self.assertEqual(spy.call_count, int(takes_tdm))
                self.assertTrue(_bits_equal(got, _triton_at_tdm_tile(c)))

    def test_whole_blocks_read_as_one_piece(self):
        """The rows the indexer selects from a paged pool, from rows of one token on: the
        bits of the kernel that looks up every token, or in few rows, which are split
        and added up in another order, its values."""
        blocks_tdm = sparse_attn._sparse_blocks_tdm_module()
        launch = "launch_sparse_prefill_blocks_tdm"
        fp8, bf16 = torch.float8_e4m3fn, torch.bfloat16
        for seed, (entries, dtype, page_size, splits) in enumerate(
            (
                ([(0, 2600)], fp8, PAGE, 1),
                ([(9000, 700), (0, 3), (2045, 900), (511, 1)], fp8, PAGE, 1),
                ([(9000, 700), (30, 900)], bf16, PAGE, 1),
                ([(9000, 300), (2045, 90), (0, 9)], fp8, PAGE, 2),
                ([(9000, 40), (2, 8)], fp8, PAGE, 16),
                ([(9000, 1)], fp8, PAGE, 16),
                ([(0, 1)], fp8, PAGE, 16),
                ([(9000, 700)], fp8, None, None),
                ([(9000, 700)], fp8, 6, None),
            )
        ):
            with self.subTest(entries=entries, dtype=dtype, page_size=page_size):
                c = _block_case(entries, dtype, seed=seed)
                with patch.object(
                    blocks_tdm, launch, wraps=getattr(blocks_tdm, launch)
                ) as spy:
                    got = sparse_attn.sparse_gqa_paged_prefill_triton(
                        **c, page_size=page_size
                    )
                self.assertEqual(spy.called, splits is not None)
                with patch.object(
                    sparse_attn, "_get_best_config", return_value=TDM_TILE
                ):
                    want = sparse_attn.sparse_gqa_paged_prefill_triton(**c)
                self.assertFalse(torch.isnan(got.float()).any().item())
                if splits is not None and splits > 1:
                    self.assertEqual(spy.call_args.kwargs["out"].shape[2], splits)
                    row_error = (got.float() - want.float()).norm(dim=(1, 2))
                    row_error /= want.float().norm(dim=(1, 2))
                    self.assertLess(row_error.max().item(), 1e-2)
                else:
                    self.assertTrue(_bits_equal(got, want))

    def test_fresh_prompts(self):
        """BF16 K/V of the prompts themselves: the bits of the Triton kernel at the same
        tile, for rows of one token up to more than the selection holds."""
        from sglang.srt.layers.attention.qsa import sparse_prefill_tdm

        for seed, (news, takes_tdm) in enumerate(
            (([2600], True), ([1, 700, 3, 2100], True), ([512], True), ([511], False))
        ):
            with self.subTest(news=news):
                args = _fresh_case(news, seed=seed)
                with patch.object(
                    sparse_prefill_tdm,
                    "sparse_prefill_tdm",
                    wraps=sparse_prefill_tdm.sparse_prefill_tdm,
                ) as spy:
                    got = sparse_attn.sparse_gqa_fwd_interface_triton(*args)
                self.assertEqual(spy.call_count, int(takes_tdm))
                with (
                    patch.object(
                        sparse_attn, "_use_sparse_prefill_tdm", return_value=False
                    ),
                    patch.object(
                        sparse_attn, "_get_best_config", return_value=FRESH_TILE
                    ),
                ):
                    want = sparse_attn.sparse_gqa_fwd_interface_triton(*args)
                self.assertFalse(torch.isnan(got.float()).any().item())
                if takes_tdm:
                    self.assertTrue(_bits_equal(got, want))


FRESH_TILE = (32, 1, 2)
PAGE = 64
DEVICE = "cuda"


def _block_case(entries, dtype, *, seed):
    """entries: [(prefix, rows)] over a pool of pages in random order, with the rows the
    indexer selects: whole blocks, then the tokens past the last one, then -1."""
    from sglang.srt.layers.attention.qsa.kernel import triton_expand_qsa_block_indices

    torch.manual_seed(seed)
    lengths = [prefix + rows for prefix, rows in entries]
    pages = [length // PAGE + 1 for length in lengths]
    order = torch.randperm(sum(pages) + 8, device="cuda").to(torch.int32)
    offsets = torch.arange(PAGE, dtype=torch.int32, device="cuda")
    table = torch.zeros(
        (len(entries), max(pages) * PAGE), dtype=torch.int32, device="cuda"
    )
    for i, own in enumerate(order[: sum(pages)].split(pages)):
        table[i, : own.numel() * PAGE] = (own[:, None] * PAGE + offsets).flatten()
    pool = order.numel() * PAGE
    k, v = (
        torch.randn((pool, KV_HEADS, HEAD_DIM), device="cuda").to(dtype)
        for _ in range(2)
    )
    visible = torch.cat([torch.arange(p + 1, p + r + 1) for p, r in entries]).cuda()
    blocks = visible // 4
    pick = torch.rand((visible.numel(), int(blocks.max()) + TOPK // 4), device="cuda")
    column = torch.arange(pick.shape[1], device="cuda")[None]
    pick = pick.masked_fill_(column >= blocks[:, None], 2)
    pick = pick.topk(TOPK // 4, dim=1, largest=False)
    pick = torch.where(pick.values < 1, pick.indices, -1).to(torch.int32)
    news = torch.tensor([rows for _, rows in entries])
    total = torch.tensor(lengths).repeat_interleave(news).to(torch.int32).cuda()
    return dict(
        q=torch.randn((visible.numel(), Q_HEADS, HEAD_DIM), device="cuda").bfloat16(),
        k_cache=k,
        v_cache=v,
        slot_table=table,
        indices=triton_expand_qsa_block_indices(pick, visible - 1, total, 4, TOPK),
        cu_q=F.pad(news.cumsum(0), (1, 0)).to(torch.int32).cuda(),
        kv_lens=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        scale=SCALE,
        max_q=int(news.max()),
    )


def _fresh_case(news, *, seed):
    """Prompts without a cached prefix: K/V are column slices of the qkv projection, a
    row selects from its own prompt's tokens up to itself, in random order."""
    torch.manual_seed(seed)
    rows, width = sum(news), KV_HEADS * HEAD_DIM
    qkv = torch.randn((rows, 128 + 2 * width), device="cuda").to(torch.bfloat16)
    k = qkv[:, 128 : 128 + width].view(rows, KV_HEADS, HEAD_DIM)
    v = qkv[:, 128 + width :].view(rows, KV_HEADS, HEAD_DIM)
    indices = torch.full((rows, TOPK + 3), -1, dtype=torch.int32, device="cuda")
    start = 0
    for n in news:
        order = torch.rand((n, n), device="cuda")
        order.masked_fill_(torch.ones_like(order, dtype=torch.bool).triu(1), 2)
        picked = order.topk(min(TOPK + 3, n), dim=1, largest=False)
        rows_of_prompt = torch.where(picked.values < 1, picked.indices, -1)
        indices[start : start + n, : rows_of_prompt.shape[1]] = rows_of_prompt
        start += n
    q = torch.randn((rows, Q_HEADS, HEAD_DIM), device="cuda").to(torch.bfloat16)
    bounds = F.pad(torch.tensor(news).cumsum(0), (1, 0)).to(torch.int32).cuda()
    return q, k, v, max(news), indices, bounds, SCALE


_ATTENTION_KERNELS = (
    "_sparse_blocks_tdm_kernel",
    "_sparse_gqa_decode_combine",
    "_sparse_prefill_tdm_kernel",
)
_MOST = 16384


def _serving_backend(kv_dtype):
    """A QSA backend over an empty pool, and the attention layer it serves."""
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.test.mem_cache_utils import routed

    kv = torch.zeros((PAGE, KV_HEADS, HEAD_DIM), dtype=kv_dtype, device=DEVICE)
    backend = QwenSparseAttnBackend()
    backend.token_to_kv_pool = routed(
        SimpleNamespace(
            get_key_buffer=lambda layer_id: kv,
            get_value_buffer=lambda layer_id: kv,
            set_kv_buffer=lambda *args: None,
            page_size=PAGE,
        )
    )
    backend.qsa_profile = SimpleNamespace(block_topk=TOPK // 4)
    backend.compress_ratio = 4
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.zeros((17, _MOST + 64), dtype=torch.int32, device=DEVICE)
    )
    attention = RadixAttention(
        num_heads=Q_HEADS,
        head_dim=HEAD_DIM,
        scaling=SCALE,
        num_kv_heads=KV_HEADS,
        layer_id=0,
    )
    return backend, attention


def _forward_extend(backend, attention, *, rows, prefix):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    requests = min(rows, 1 + rows % 17)
    news = [rows - requests + 1] + [1] * (requests - 1)
    lengths = [prefix + n for n in news]

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty((rows, *shape), dtype=dtype, device=DEVICE)

    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        token_to_kv_pool=backend.token_to_kv_pool,
        out_cache_loc=None,
        extend_seq_lens=torch.tensor(news, dtype=torch.int32),
        extend_seq_lens_cpu=news,
        seq_lens=torch.tensor(lengths),
        seq_lens_cpu=lengths,
        req_pool_indices=torch.arange(requests, device=DEVICE),
    )
    backend.forward_extend(
        empty(Q_HEADS * HEAD_DIM),
        empty(KV_HEADS, HEAD_DIM),
        empty(KV_HEADS, HEAD_DIM),
        attention,
        batch,
        topk_indices=empty(TOPK + 3, dtype=torch.int32),
    )


class _Recorded(Exception):
    pass


class _Builds:
    """Within ``recorded``, Triton launches stop at the key of the build they need."""

    def __init__(self):
        self.keys = set()

    def recorded(self):
        from triton.runtime import jit

        launch, key_of = jit.JITFunction.run, jit.compute_cache_key

        def run(kernel, *args, **kwargs):
            try:
                launch(kernel, *args, **kwargs)
            except _Recorded as key:
                self.keys.add((kernel.fn.__name__, *key.args))

        def stop(*args):
            raise _Recorded(key_of(*args))

        return patch.multiple(jit, compute_cache_key=stop), patch.object(
            jit.JITFunction, "run", run
        )


@unittest.skipUnless(
    _gfx1250() and sparse_attn._sparse_blocks_tdm_module() is not None,
    "gfx1250 with Gluon's cdna5 ops",
)
class TestQSASparsePrefillPrewarm(CustomTestCase):
    """A build made while serving stalls every request for more than a second."""

    def _warmup(self, at_init, backend, attention):
        """The part of ``BaseRunner._warmup`` that builds these kernels."""
        tlx_runtime.load_utlx_plugin()
        key, run = at_init.recorded()
        with key, run:
            backend.prewarm_prefill_kernels(torch.nn.ModuleList([attention]))

    def _check(self, at_init, serving):
        asked = {build for build in serving.keys if build[0] in _ATTENTION_KERNELS}
        self.assertEqual(asked - at_init.keys, set())
        # Every number of splits was asked for.
        names = [name for name, _ in asked]
        self.assertEqual(names.count("_sparse_blocks_tdm_kernel"), 5)

    def test_every_number_of_rows(self):
        """Behind a cached prefix and without one, in batches whose number of requests,
        slot table, and dtype and alignment of the bounds change too."""
        q = torch.empty((_MOST, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=DEVICE)
        fresh = torch.empty((_MOST, KV_HEADS, HEAD_DIM), dtype=q.dtype, device=DEVICE)
        indices = torch.empty((_MOST + 3, TOPK + 3), dtype=torch.int32, device=DEVICE)
        bounds = [
            torch.empty(32, dtype=dtype, device=DEVICE)[start:]
            for dtype in (torch.int32, torch.int64)
            for start in (0, 1)
        ]
        for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            backend, attention = _serving_backend(kv_dtype)
            pool = backend.token_to_kv_pool.layer_router.read(0).key()
            at_init, serving = _Builds(), _Builds()
            self._warmup(at_init, backend, attention)
            # What Inductor does when torch.compile first generates Triton code.
            with contextlib.suppress(ImportError):
                import triton.language.extra.tlx  # noqa: F401
            key, run = serving.recorded()
            with key, run:
                for rows in range(1, _MOST + 1):
                    requests, lens = 1 + rows % 17, bounds[rows % 4]
                    table = indices[rows % 3 :, rows % 2 :][
                        :requests, : 1 + rows % 2049
                    ]
                    tokens = indices[rows % 3 : rows % 3 + rows]
                    x = (q[:rows], pool, pool, table, tokens)
                    x += (lens[: requests + 1], lens[:requests], SCALE)
                    sparse_attn.sparse_gqa_paged_prefill_triton(
                        *x, max_q=rows, page_size=PAGE
                    )
                    k, tokens = fresh[:rows], indices[:rows]
                    x = (q[:rows], k, k, rows, tokens, lens[: requests + 1], SCALE)
                    sparse_attn.sparse_gqa_fwd_interface_triton(*x)
            with self.subTest(kv_dtype=kv_dtype):
                self._check(at_init, serving)

    def test_warmup_loads_the_plugin_before_it_builds(self):
        """uTLX changes the key of every Triton build once it is loaded."""
        loaded = []
        runner = SimpleNamespace(model_runner=SimpleNamespace(device="cuda"))
        with (
            patch.object(tlx_runtime, "load_utlx_plugin", lambda: loaded.append(1)),
            patch.object(
                base_runner,
                "attach_flashinfer_managed_autotune_cache",
                side_effect=_Recorded,
            ),
            self.assertRaises(_Recorded),
        ):
            base_runner.BaseRunner._warmup(runner)
        self.assertEqual(loaded, [1])

    def test_torch_compile_changes_no_key_after_warmup(self):
        """In a fresh interpreter: loading uTLX is all that torch.compile does to them."""
        code = """
import torch
from sglang.kernels.jit.utils.tlx_runtime import load_utlx_plugin
load_utlx_plugin()
import triton.backends.amd.compiler as hip
from triton import knobs
state = lambda: (knobs.runtime.add_stages_inspection_hook, hip.HIPOptions)
before = state()
torch.compile(lambda x: (x * 2).sum())(torch.ones(64, device="cuda"))
assert "triton.language.extra" in __import__("sys").modules
assert state() == before
"""
        subprocess.run([sys.executable, "-c", code], check=True, timeout=120)

    def test_the_calls_of_the_backend(self):
        limits = [2**i + j for i in range(14) for j in (-1, 0, 1)]
        for kv_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            backend, attention = _serving_backend(kv_dtype)
            at_init, serving = _Builds(), _Builds()
            self._warmup(at_init, backend, attention)
            # What Inductor does when torch.compile first generates Triton code.
            with contextlib.suppress(ImportError):
                import triton.language.extra.tlx  # noqa: F401
            key, run = serving.recorded()
            with key, run:
                for rows in (*limits[1:], 777, 5001, _MOST):
                    for prefix in (rows % 50 + 1, 0):
                        _forward_extend(backend, attention, rows=rows, prefix=prefix)
            with self.subTest(kv_dtype=kv_dtype):
                self._check(at_init, serving)


def _qkv(tokens, heads, kv_heads, pad, seed):
    """q_gate and k as the model gets them: column slices of the qkv projection."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    width = (heads * 2 + kv_heads * 2) * HEAD_DIM
    qkv = torch.randn((tokens, width + pad), device="cuda", generator=g).mul(2)
    q_gate, k, _ = qkv.to(torch.bfloat16)[:, :width].split(
        [heads * 2 * HEAD_DIM, kv_heads * HEAD_DIM, kv_heads * HEAD_DIM], dim=-1
    )
    q_weight, k_weight = (
        torch.randn(HEAD_DIM, device="cuda", generator=g).mul(0.1).to(torch.bfloat16)
        for _ in range(2)
    )
    return q_gate, k, q_weight, k_weight


def _qk_norm_gate(case, heads, rows_kernel):
    q_gate, k, q_weight, k_weight = case
    if rows_kernel:
        force = patch.object(qk_norm, "_QK_NORM_GATE_ROWS_MIN_Q_ROWS", 0)
    else:
        force = patch.object(qk_norm, "_use_qk_norm_gate_rows", return_value=False)
    with force:
        return qk_norm.fused_qk_gemma_rmsnorm_with_gate(
            q_gate, k, q_weight, k_weight, 1e-6, HEAD_DIM, heads
        )


@unittest.skipUnless(
    _gfx1250() and qk_norm._qk_norm_gate_rows_launcher() is not None,
    "the many-rows q / k norm kernel runs on gfx1250 with Gluon",
)
class TestQKNormGateRows(CustomTestCase):
    def test_against_one_row_per_cta(self):
        layouts = ((24, 2, 0), (24, 2, 1), (5, 1, 0), (3, 3, 0))
        for seed, ((heads, kv_heads, pad), tokens) in enumerate(
            (layout, tokens)
            for layout in layouts
            for tokens in (1, 7, 37, 257, 2048, 16000)
        ):
            with self.subTest(heads=heads, kv_heads=kv_heads, pad=pad, tokens=tokens):
                case = _qkv(tokens, heads, kv_heads, pad, seed)
                want = _qk_norm_gate(case, heads, rows_kernel=False)
                got = _qk_norm_gate(case, heads, rows_kernel=True)
                for name, a, b in zip(("q", "k", "gate"), want, got):
                    self.assertTrue(_bits_equal(a, b), name)

    def test_dispatch(self):
        threshold = qk_norm._QK_NORM_GATE_ROWS_MIN_Q_ROWS
        for tokens, takes_rows_kernel in (
            (threshold // 24 - 1, False),
            (threshold // 24, True),
            (16000, True),
        ):
            with self.subTest(tokens=tokens):
                case = _qkv(tokens, 24, 2, 0, tokens)
                q_gate, k, q_weight, k_weight = case
                taken = qk_norm._use_qk_norm_gate_rows(
                    q_gate.view(tokens, 24, -1),
                    k.view(tokens, 2, -1),
                    q_weight,
                    k_weight,
                )
                self.assertEqual(taken, takes_rows_kernel)
                got = qk_norm.fused_qk_gemma_rmsnorm_with_gate(
                    q_gate, k, q_weight, k_weight, 1e-6, HEAD_DIM, 24
                )
                want = _qk_norm_gate(case, 24, rows_kernel=False)
                for name, a, b in zip(("q", "k", "gate"), want, got):
                    self.assertTrue(_bits_equal(a, b), name)


if __name__ == "__main__":
    unittest.main()
