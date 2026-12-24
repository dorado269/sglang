"""HIP QSA split-K decode vs a torch sparse-GQA reference."""

import unittest
from unittest import mock

import torch

import sglang.srt.layers.attention.qsa.sparse_attn as sparse_attn
from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_decode_splitk_triton
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")


def _torch_sparse_gqa_decode(
    q, k_cache, v_cache, req_to_token, row_req_pool_indices, indices, seq_lens, scale
):
    """Eager sparse GQA: gather selected pool slots, then attention in fp32."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    out = torch.empty_like(q)
    for r in range(rows):
        req = int(row_req_pool_indices[r].item())
        sl = int(seq_lens[r].item())
        sel = indices[r]
        valid = (sel >= 0) & (sel < sl)
        pos = sel[valid].long()
        if pos.numel() == 0:
            out[r].zero_()
            continue
        slots = req_to_token[req, pos].long()
        k = k_cache[slots].float()  # [S, kv, d]
        v = v_cache[slots].float()
        qr = q[r].float()  # [qh, d]
        o_heads = []
        for qh in range(num_q_heads):
            kvh = qh // group
            scores = (qr[qh] @ k[:, kvh, :].T) * scale
            weights = torch.softmax(scores, dim=-1)
            o_heads.append(weights @ v[:, kvh, :])
        out[r] = torch.stack(o_heads, dim=0).to(q.dtype)
    return out


@unittest.skipUnless(is_hip() and torch.cuda.is_available(), "ROCm-only kernel")
class TestQsaHipSplitkDecode(CustomTestCase):
    def test_splitk_matches_torch_reference(self):
        torch.manual_seed(7)
        device = torch.device("cuda")
        rows, num_q_heads, num_kv_heads, head_dim, topk, pool = 4, 8, 2, 128, 128, 512
        scale = head_dim**-0.5
        q = torch.randn(
            rows, num_q_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        k_cache = torch.randn(
            pool, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        v_cache = torch.randn(
            pool, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        req_to_token = torch.arange(pool, dtype=torch.int32, device=device).view(1, -1)
        req_to_token = req_to_token.expand(2, -1).contiguous()
        row_req = torch.zeros(rows, dtype=torch.int32, device=device)
        row_req[rows // 2 :] = 1
        seq_lens = torch.full((rows,), 256, dtype=torch.int32, device=device)
        # Distinct contiguous windows so both kernels see the same selection.
        indices = torch.stack(
            [
                torch.arange(i * 16, i * 16 + topk, dtype=torch.int32, device=device)
                for i in range(rows)
            ]
        )
        indices = indices.clamp(max=255)

        got = sparse_gqa_decode_splitk_triton(
            q,
            k_cache,
            v_cache,
            req_to_token,
            row_req,
            indices,
            seq_lens,
            scale,
        )
        ref = _torch_sparse_gqa_decode(
            q,
            k_cache,
            v_cache,
            req_to_token,
            row_req,
            indices,
            seq_lens,
            scale,
        )
        torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)


def _torch_sparse_gqa_decode_chunked(
    q, k_cache, v_cache, req_to_token, row_req_pool_indices, indices, seq_lens, scale
):
    """The reference above, vectorized over chunks of rows for large calls."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group = num_q_heads // num_kv_heads
    out = torch.empty_like(q)
    for start in range(0, rows, 32):
        end = min(rows, start + 32)
        sel = indices[start:end].long()
        valid = (sel >= 0) & (sel < seq_lens[start:end, None].long())
        pages = req_to_token[row_req_pool_indices[start:end].long()].long()
        slots = torch.gather(pages, 1, sel.clamp(min=0))
        k = k_cache[slots].float()  # [c, topk, kv, d]
        v = v_cache[slots].float()
        qr = q[start:end].float().view(end - start, num_kv_heads, group, head_dim)
        scores = torch.einsum("cngd,ctnd->cngt", qr, k) * scale
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        weights = torch.nan_to_num(torch.softmax(scores, dim=-1))
        o = torch.einsum("cngt,ctnd->cngd", weights, v)
        out[start:end] = o.reshape(end - start, num_q_heads, head_dim).to(q.dtype)
    return out


def _gfx1250() -> bool:
    return is_hip() and torch.cuda.is_available() and is_gfx1250_supported()


class _NoSplitLaunch:
    """Stands in for the split launch's combine kernel: a launch fails the test."""

    def __getitem__(self, grid):
        raise AssertionError(
            "the split-K launch ran instead of the transposed-score one"
        )


@unittest.skipUnless(_gfx1250(), "the transposed-score decode runs on gfx1250 only")
class TestQsaTransposedScoreDecode(CustomTestCase):
    """At >= 256 rows with one split, the decode takes the transposed-score kernel: the
    served shape (24 query / 2 KV heads of 256, fp8 K/V, 512 blocks = 2051 tokens),
    from block rows and from token rows."""

    def test_matches_the_split_kernel_and_torch(self):
        q_heads, kv_heads, dim, block_topk = 24, 2, 256, 512
        max_len, pool = 4096, 1 << 16
        scale = dim**-0.5
        for rows in (256, 768):
            g = torch.Generator(device="cuda").manual_seed(rows)
            q = torch.randn(rows, q_heads, dim, device="cuda", generator=g).bfloat16()
            k = torch.randn(pool, kv_heads, dim, device="cuda", generator=g)
            v = torch.randn(pool, kv_heads, dim, device="cuda", generator=g)
            k, v = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
            req_to_token = torch.randint(
                0, pool, (rows, max_len), device="cuda", generator=g, dtype=torch.int32
            )
            row_req = torch.arange(rows, dtype=torch.int32, device="cuda")
            seq_lens = torch.randint(
                5, max_len, (rows,), device="cuda", generator=g, dtype=torch.int32
            )
            blocks = torch.full(
                (rows, block_topk), -1, dtype=torch.int32, device="cuda"
            )
            for r, n in enumerate(seq_lens.tolist()):
                # fast_topk's layout: the row's valid blocks first, then -1.
                valid = min(n // 4, block_topk)
                pick = torch.randperm(n // 4, device="cuda", generator=g)[:valid]
                blocks[r, :valid] = pick.to(torch.int32)
            block_rows = sparse_attn.qsa_block_rows(blocks)
            token_rows = sparse_attn.qsa_token_rows(block_rows, seq_lens)
            args = (q, k, v, req_to_token, row_req)
            split = sparse_gqa_decode_splitk_triton(
                *args,
                token_rows,
                seq_lens,
                scale,
                config=sparse_attn._RETUNED_DECODE_CONFIG,
            )
            ref = _torch_sparse_gqa_decode_chunked(*args, token_rows, seq_lens, scale)
            outs = {}
            with mock.patch.object(
                sparse_attn, "_sparse_gqa_decode_combine", _NoSplitLaunch()
            ):
                for kind, selection in (("block", block_rows), ("token", token_rows)):
                    outs[kind] = sparse_gqa_decode_splitk_triton(
                        *args, selection, seq_lens, scale
                    )
            for kind, out in outs.items():
                with self.subTest(rows=rows, selection=kind):
                    torch.testing.assert_close(
                        out.float(), split.float(), rtol=1e-2, atol=1e-2
                    )
                    torch.testing.assert_close(
                        out.float(), ref.float(), rtol=2e-2, atol=2e-2
                    )
            with self.subTest(rows=rows, selection="block == token"):
                self.assertTrue(torch.equal(outs["block"], outs["token"]))


PAGE, BLOCK_TOPK, SCALE = 64, 512, 256**-0.5


def _block_row_case(rows, dtype, *, seed):
    """Verify rows, four a request, over a pool of 64-token pages in random order.
    The first requests are shorter than the selection, with one valid block less than
    it, or none; every length by the block size leaves 0 to 3 tokens. The last four rows
    are a graph's padding: one token of request 0. Pool rows outside a request hold NaN."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    requests = -(-rows // 4)
    lengths = torch.randint(2100, 12000, (requests,)).tolist()
    lengths[: min(3, requests)] = [1, 510, 2046][:requests]
    pages = [-(-(n + 4) // PAGE) for n in lengths]
    pool_pages = sum(pages) + 8
    order = torch.randperm(pool_pages, device="cuda", generator=g).to(torch.int32)
    table = torch.zeros(requests, max(pages) * PAGE, dtype=torch.int32, device="cuda")
    offsets = torch.arange(PAGE, dtype=torch.int32, device="cuda")
    start = 0
    for r, n in enumerate(pages):
        used = order[start : start + n, None] * PAGE + offsets
        table[r, : n * PAGE] = used.flatten()
        start += n
    pools = []
    for _ in range(2):
        pool = torch.full((pool_pages * PAGE, 2, 256), float("nan"), device="cuda")
        owned = (order[:start, None].long() * PAGE + offsets).flatten()
        pool[owned] = torch.randn((owned.numel(), 2, 256), device="cuda", generator=g)
        pools.append(pool.to(dtype))
    seq_lens = [lengths[r // 4] + r % 4 for r in range(rows - 4)] + [1] * 4
    row_req = [r // 4 for r in range(rows - 4)] + [0] * 4
    blocks = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32, device="cuda")
    for r, n in enumerate(seq_lens):
        pick = torch.randperm(n // 4, device="cuda", generator=g)[:BLOCK_TOPK]
        blocks[r, : pick.numel()] = pick.sort().values.to(torch.int32)
    return dict(
        q=torch.randn(rows, 24, 256, device="cuda", generator=g).bfloat16(),
        k_cache=pools[0],
        v_cache=pools[1],
        req_to_token=table,
        row_req_pool_indices=torch.tensor(row_req, dtype=torch.int32, device="cuda"),
        indices=sparse_attn.qsa_block_rows(blocks),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        scale=SCALE,
        page_size=PAGE,
    )


def _fp64_attention(c):
    tokens = sparse_attn.qsa_token_rows(c["indices"], c["seq_lens"]).long()
    out = []
    for r, q in enumerate(c["q"].double().unflatten(1, (2, 12))):
        table = c["req_to_token"][c["row_req_pool_indices"][r]]
        slots = table[tokens[r][tokens[r] >= 0]].long()
        k = c["k_cache"][slots].double().transpose(0, 1)
        v = c["v_cache"][slots].double().transpose(0, 1)
        out.append((torch.softmax(q @ k.mT * SCALE, -1) @ v).flatten(0, 1))
    return torch.stack(out)


@unittest.skipUnless(
    _gfx1250() and sparse_attn._sparse_blocks_tdm_module() is not None,
    "the TDM sparse decode kernel runs on gfx1250 with Gluon's cdna5 ops",
)
class TestQsaDecodeBlocksTdm(CustomTestCase):
    def _launches(self, c, **overrides):
        """The output, and the splits of every TDM launch."""
        tdm = sparse_attn._sparse_blocks_tdm_module()
        with mock.patch.object(
            tdm,
            "launch_sparse_decode_blocks_tdm",
            wraps=tdm.launch_sparse_decode_blocks_tdm,
        ) as spy:
            out = sparse_gqa_decode_splitk_triton(**{**c, **overrides})
        lse = [call.kwargs["lse"] for call in spy.call_args_list]
        return out, [1 if part is None else part.shape[2] for part in lse]

    def test_no_less_exact_than_the_split_kernel(self):
        error = lambda x, ref: ((x.double() - ref).norm() / ref.norm()).item()
        for dtype, all_rows in (
            (torch.float8_e4m3fn, (24, 46, 96, 400, 768)),
            (torch.bfloat16, (12, 96, 400)),
        ):
            for rows in all_rows:
                with self.subTest(dtype=dtype, rows=rows):
                    c = _block_row_case(rows, dtype, seed=rows)
                    ref = _fp64_attention(c)
                    got, splits = self._launches(c)
                    self.assertEqual(len(splits), 1)
                    config = sparse_attn._RETUNED_DECODE_CONFIG
                    split = sparse_gqa_decode_splitk_triton(**c, config=config)
                    self.assertTrue(torch.isfinite(got).all())
                    self.assertLess(error(got, ref), 1.05 * error(split, ref))
                    # Row by row: the norm of the whole output hides a wrong row.
                    row_error = (got.double() - ref).norm(dim=(1, 2))
                    row_error /= ref.norm(dim=(1, 2))
                    self.assertLess(row_error.max().item(), 1e-2)

    def test_replayed_from_a_graph(self):
        for rows in (96, 768):
            c = _block_row_case(rows, torch.float8_e4m3fn, seed=rows)
            want, _ = self._launches(c)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = sparse_gqa_decode_splitk_triton(**c)
            for _ in range(200):
                graph.replay()
                self.assertTrue(torch.equal(out, want))

    def test_calls_it_does_not_take(self):
        c = _block_row_case(96, torch.float8_e4m3fn, seed=1)
        self.assertEqual(self._launches(c)[1], [8])
        tokens = sparse_attn.qsa_token_rows(c["indices"], c["seq_lens"])
        self.assertEqual(self._launches(c, indices=tokens)[1], [])
        self.assertEqual(self._launches(c, num_splits=2)[1], [])
        # A page that does not hold whole blocks, or that the caller does not know.
        for page_size in (None, 1, 2, 6):
            self.assertEqual(self._launches(c, page_size=page_size)[1], [])
        # Heads swapped in memory: a block is no longer one piece of the pool.
        strided = {
            name: c[name].transpose(0, 1).contiguous().transpose(0, 1)
            for name in ("k_cache", "v_cache")
        }
        self.assertEqual(self._launches(c, **strided)[1], [])
        few = {
            name: c[name][:8]
            for name in ("q", "row_req_pool_indices", "indices", "seq_lens")
        }
        self.assertEqual(self._launches(c, **few)[1], [])


if __name__ == "__main__":
    unittest.main()
