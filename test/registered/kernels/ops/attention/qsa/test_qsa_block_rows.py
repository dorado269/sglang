"""QSA block rows (qsa_block_rows): the split-K decode reading block rows gives the output
of it reading the token rows of qsa_token_rows, which every other consumer of the decode
top-k receives instead."""

import pytest
import torch

from sglang.srt.layers.attention.qsa.sparse_attn import (
    qsa_block_rows,
    qsa_token_rows,
    sparse_gqa_decode_splitk_triton,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

Q_HEADS, KV_HEADS, DIM = 16, 2, 256
BLOCK_TOPK, MAX_LEN = 512, 4096


def _inputs(rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    slots = rows * MAX_LEN
    q = torch.randn(rows, Q_HEADS, DIM, device="cuda", generator=g).bfloat16()
    k = torch.randn(slots, KV_HEADS, DIM, device="cuda", generator=g).bfloat16()
    v = torch.randn(slots, KV_HEADS, DIM, device="cuda", generator=g).bfloat16()
    req_to_token = torch.randperm(slots, device="cuda", generator=g)
    req_to_token = req_to_token.view(rows, MAX_LEN).to(torch.int32)
    seq_lens = torch.randint(5, MAX_LEN, (rows,), device="cuda", generator=g)
    blocks = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32, device="cuda")
    for r, n in enumerate(seq_lens.tolist()):
        # fast_topk's layout: the row's valid blocks first, then -1.
        valid = min(n // 4, BLOCK_TOPK)
        pick = torch.randperm(n // 4, device="cuda", generator=g)[:valid]
        blocks[r, :valid] = pick.to(torch.int32)
    rows_req = torch.arange(rows, dtype=torch.int32, device="cuda")
    return q, k, v, req_to_token, rows_req, blocks, seq_lens.to(torch.int32)


@pytest.mark.parametrize("rows", [1, 4, 16, 40])
def test_token_rows_give_the_block_rows_output(rows: int) -> None:
    q, k, v, req_to_token, rows_req, blocks, seq_lens = _inputs(rows, rows)
    block_rows = qsa_block_rows(blocks)
    token_rows = qsa_token_rows(block_rows, seq_lens)
    assert block_rows.dim() == 3 and token_rows.dim() == 2
    assert qsa_token_rows(token_rows, seq_lens) is token_rows
    scale = DIM**-0.5
    out_blocks = sparse_gqa_decode_splitk_triton(
        q, k, v, req_to_token, rows_req, block_rows, seq_lens, scale
    )
    out_tokens = sparse_gqa_decode_splitk_triton(
        q, k, v, req_to_token, rows_req, token_rows, seq_lens, scale
    )
    assert torch.equal(out_blocks, out_tokens)
