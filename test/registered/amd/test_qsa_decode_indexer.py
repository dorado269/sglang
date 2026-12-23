"""QSA graph-decode indexer prep on gfx1250: the fused q prep + key compression
kernel against the separate q-prep and key-compression kernels, bit for bit
(index q, raw-K ring, RoPE-coordinate ring, compressed keys).

Geometry of a graph decode / verify / draft-extend batch: requests of
rows_per_cta consecutive rows, ring slot req * RING + pos % RING, row t's group
the RATIO positions ending at its position (earlier steps' ring entries or rows
of this launch), a compressed write only on group boundaries (else the inert
slot 0). Padded rows belong to request 0, as the graph runner fills them: both
paths store them into request 0's ring rows racily, so those rows and compressed
slot 0 are not compared.

bf16 and fp16 only: on ROCm the launchers' tensor checks take the fp8 cache as
uint8 storage, which the Python wrappers do not pass.

The overlap test runs the real Qwen4ExpAttentionDecoderLayer.self_attention on
stand-in layers (a Q/K/V/gate GEMM on the current stream; the index GEMM, the
fused prep and a dense score + top-k on the qsa_indexer stream), captures two
layers into a graph and replays it on new batches against the same layers run
eagerly in series, bit for bit (q, k, v, gate, top-k, rings, compressed keys).
"""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.qsa_indexer import (
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
    qsa_index_q_prep_compress,
)
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")

NUM_Q_HEADS, Q_HEADS_PADDED, RING, EPS = 4, 8, 16, 1e-6
POSITIONS = 1 << 18
AXIS_OFFSETS = (0, 7, 13)
HIDDEN, ATTN_HEADS, KV_HEADS, HEAD_DIM = 1024, 16, 2, 128
GRAPH_REQUESTS, GRAPH_ROWS_PER_REQUEST, TOPK = 24, 4, 16


def _gfx1250() -> bool:
    return torch.cuda.is_available() and is_hip() and is_gfx1250_supported()


def _case(
    *,
    requests,
    rows_per_cta,
    padded,
    ratio,
    num_axes,
    head_dim,
    rotary_dim,
    dtype,
    ring_coordinates_known,
    seed,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    reqs = requests + padded
    rows = reqs * rows_per_cta
    req = torch.cat(
        [torch.arange(1, requests + 1), torch.zeros(padded, dtype=torch.long)]
    ).to(dev)
    base = torch.randint(1000, POSITIONS // 2, (reqs,), device=dev, generator=g)
    base[requests:] = 0
    req = req.repeat_interleave(rows_per_cta)
    pos = base.repeat_interleave(rows_per_cta) + torch.arange(
        rows_per_cta, device=dev
    ).repeat(reqs)
    real = req > 0

    qk = torch.randn((rows, (NUM_Q_HEADS + 1) * head_dim), device=dev, generator=g).mul(
        2
    )
    qk = qk.to(dtype)
    offsets = torch.tensor(AXIS_OFFSETS[:num_axes], device=dev)
    positions = pos[None] + offsets[:, None]
    cos_sin = torch.randn((POSITIONS, rotary_dim), device=dev, generator=g)
    axis_map = (torch.arange(rotary_dim // 2, device=dev) % num_axes).to(torch.int32)
    q_weight, k_weight = (
        torch.randn(head_dim, device=dev, generator=g).mul(0.1).to(dtype)
        for _ in range(2)
    )

    slots = req * RING + pos % RING
    members = pos[:, None] - (ratio - 1) + torch.arange(ratio, device=dev)[None]
    group_locs = (req[:, None] * RING + members % RING).to(torch.int32)
    boundary = real & ((pos + 1) % ratio == 0)
    write_locs = torch.where(boundary, torch.arange(1, rows + 1, device=dev), 0)

    num_slots = (requests + 1) * RING
    key_state = torch.randn((num_slots, head_dim), device=dev, generator=g).mul(2)
    key_state = key_state.to(dtype)
    rope_buffer = torch.randint(0, POSITIONS, (num_slots, 3), device=dev, generator=g)
    if ring_coordinates_known:
        # Earlier steps' entries hold their own coordinates, as in serving.
        ring_pos = (
            base[:requests, None] - RING + torch.arange(RING, device=dev)
        ).clamp(min=0)
        ring_slots = (torch.arange(1, requests + 1, device=dev)[:, None] * RING) + (
            ring_pos % RING
        )
        all_axes = torch.tensor(
            [AXIS_OFFSETS[a] if a < num_axes else 0 for a in range(3)], device=dev
        )
        rope_buffer[ring_slots.flatten()] = ring_pos.flatten()[:, None] + all_axes[None]
    compressed = torch.zeros((rows + 1, head_dim), device=dev, dtype=dtype)
    return dict(
        qk=qk,
        positions=positions,
        cos_sin=cos_sin,
        axis_map=axis_map,
        q_weight=q_weight,
        k_weight=k_weight,
        slots=slots,
        key_state=key_state,
        rope_buffer=rope_buffer,
        group_locs=group_locs,
        write_locs=write_locs.to(torch.int32),
        compressed=compressed,
        ratio=ratio,
        rotary_dim=rotary_dim,
        rows_per_cta=rows_per_cta,
        compared_slots=slice(RING if padded else 0, None),
    )


def _separate(c, is_neox):
    key_state, rope_buffer, compressed = (
        c[n].clone() for n in ("key_state", "rope_buffer", "compressed")
    )
    q = qsa_index_q_norm_rope_store(
        c["qk"],
        c["positions"],
        c["cos_sin"],
        c["axis_map"],
        c["q_weight"],
        c["slots"],
        key_state,
        rope_buffer,
        NUM_Q_HEADS,
        c["rotary_dim"],
        EPS,
        is_neox,
        q_heads_padded=Q_HEADS_PADDED,
    )
    qsa_index_k_compress_store(
        key_state,
        c["group_locs"],
        rope_buffer,
        c["cos_sin"],
        c["axis_map"],
        c["k_weight"],
        c["write_locs"],
        compressed,
        c["ratio"],
        c["rotary_dim"],
        EPS,
        is_neox,
    )
    return q, key_state, rope_buffer, compressed


def _fused(c, is_neox):
    key_state, rope_buffer, compressed = (
        c[n].clone() for n in ("key_state", "rope_buffer", "compressed")
    )
    q = qsa_index_q_prep_compress(
        c["qk"],
        c["positions"],
        c["cos_sin"],
        c["axis_map"],
        c["q_weight"],
        c["slots"],
        key_state,
        rope_buffer,
        NUM_Q_HEADS,
        c["rotary_dim"],
        EPS,
        is_neox,
        Q_HEADS_PADDED,
        c["qk"].dtype,
        c["group_locs"],
        c["k_weight"],
        c["write_locs"],
        compressed,
        c["ratio"],
        EPS,
        c["rows_per_cta"],
    )
    return q, key_state, rope_buffer, compressed


def _bits(t):
    return torch.int16 if t.element_size() == 2 else t.dtype, t


@unittest.skipUnless(_gfx1250(), "the fused graph-decode indexer prep runs on gfx1250")
class TestQSADecodeIndexerPrep(CustomTestCase):
    def _check(self, dtype, head_dim, rotary_dim, is_neox):
        cases = itertools.product(
            (1, 2, 3, 4), (4, 2, 8), (1, 3), (0, 2), (True, False)
        )
        for seed, (rows_per_cta, ratio, num_axes, padded, known) in enumerate(cases):
            c = _case(
                requests=5 if seed % 2 else 24,
                rows_per_cta=rows_per_cta,
                padded=padded,
                ratio=ratio,
                num_axes=num_axes,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                dtype=dtype,
                ring_coordinates_known=known,
                seed=seed,
            )
            with self.subTest(
                rows_per_cta=rows_per_cta,
                ratio=ratio,
                num_axes=num_axes,
                padded=padded,
                ring_coordinates_known=known,
            ):
                expected, got = _separate(c, is_neox), _fused(c, is_neox)
                kept = c["compared_slots"]
                for name, want, have in (
                    ("q", expected[0], got[0]),
                    ("raw-K ring", expected[1][kept], got[1][kept]),
                    ("RoPE ring", expected[2][kept], got[2][kept]),
                    ("compressed keys", expected[3][1:], got[3][1:]),
                ):
                    (bits, want), (_, have) = _bits(want), _bits(have)
                    self.assertTrue(torch.equal(want.view(bits), have.view(bits)), name)

    def test_bf16(self):
        self._check(torch.bfloat16, 128, 64, True)

    def test_fp16(self):
        self._check(torch.float16, 128, 64, True)

    def test_full_rotary_gptj_pairing(self):
        self._check(torch.bfloat16, 64, 64, False)


class _OverlapLayer:
    """Stand-in Qwen4ExpAttentionDecoderLayer for its real self_attention: the
    projection and indexer run real GEMMs and the fused prep on this layer's
    rings and compressed keys; the attention copies its inputs."""

    is_qsa = True
    alt_stream = None
    kv_fp4_quant = False

    def __init__(self, indexer_stream, state, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self._qsa_indexer_stream = indexer_stream
        self.state = state
        q_width, kv_width = ATTN_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
        self.widths = [q_width, kv_width, kv_width, q_width]
        self.qkv_weight, self.index_weight = (
            torch.randn((HIDDEN, width), device="cuda", generator=g)
            .div(HIDDEN**0.5)
            .to(torch.bfloat16)
            for width in (sum(self.widths), (NUM_Q_HEADS + 1) * HEAD_DIM)
        )
        self.calls = []

    def _prepare_qkv_gate(self, *, positions, hidden_states, forward_batch):
        self.calls.append(("qkv", torch.cuda.current_stream()))
        return torch.mm(hidden_states, self.qkv_weight).split(self.widths, dim=-1)

    def _compute_qsa_topk_indices(self, hidden_states, positions, forward_batch):
        self.calls.append(("indexer", torch.cuda.current_stream()))
        b, s = forward_batch, self.state
        q = qsa_index_q_prep_compress(
            torch.mm(hidden_states, self.index_weight),
            positions,
            b.cos_sin,
            b.axis_map,
            s["q_weight"],
            b.slots,
            s["key_state"],
            s["rope_buffer"],
            NUM_Q_HEADS,
            b.rotary_dim,
            EPS,
            True,
            Q_HEADS_PADDED,
            hidden_states.dtype,
            b.group_locs,
            s["k_weight"],
            b.write_locs,
            s["compressed"],
            b.ratio,
            EPS,
            GRAPH_ROWS_PER_REQUEST,
        )
        # Compressed slot 0 takes the racy writes of non-boundary and padded rows.
        scores = torch.einsum(
            "thd,sd->ts", q[:, :NUM_Q_HEADS].float(), s["compressed"][1:].float()
        )
        return scores.topk(TOPK, dim=-1).indices.to(torch.int32)

    def attn(self, q, k, v, forward_batch, *, topk_indices, output_gate):
        # Copies on the current stream, which reads the top-k after the join.
        self.seen = dict(
            q=q.clone(),
            k=k.clone(),
            v=v.clone(),
            gate=output_gate.clone(),
            topk=topk_indices.clone(),
        )
        return q

    def o_proj(self, x):
        return x[:, :HIDDEN], None


@unittest.skipUnless(_gfx1250(), "the decode indexer overlaps on gfx1250")
class TestQSADecodeIndexerOverlap(CustomTestCase):
    def test_graph_replay_against_serial(self):
        from sglang.srt.models import qwen4_exp
        from sglang.srt.runtime_context import get_stream

        num_layers = 2
        per_step = (
            "positions",
            "cos_sin",
            "axis_map",
            "slots",
            "group_locs",
            "write_locs",
        )
        per_layer = ("q_weight", "k_weight", "key_state", "rope_buffer", "compressed")

        def cases(requests, seed):
            return [
                _case(
                    requests=requests,
                    rows_per_cta=GRAPH_ROWS_PER_REQUEST,
                    padded=GRAPH_REQUESTS - requests,
                    ratio=4,
                    num_axes=3,
                    head_dim=HEAD_DIM,
                    rotary_dim=64,
                    dtype=torch.bfloat16,
                    ring_coordinates_known=True,
                    seed=seed * num_layers + i,
                )
                for i in range(num_layers)
            ]

        first = cases(GRAPH_REQUESTS, 0)
        batch = SimpleNamespace(
            **{n: first[0][n].clone() for n in per_step}, ratio=4, rotary_dim=64
        )
        stream = get_stream("qsa_indexer")
        layers = [
            _OverlapLayer(stream, {n: c[n].clone() for n in per_layer}, seed=i)
            for i, c in enumerate(first)
        ]
        hidden = torch.empty(
            (GRAPH_REQUESTS * GRAPH_ROWS_PER_REQUEST, HIDDEN),
            device="cuda",
            dtype=torch.bfloat16,
        )

        def forward():
            # Written on the current stream: the indexer has to wait for it.
            h = hidden.mul(2)
            for layer in layers:
                h = qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention(
                    layer, batch.positions, h, batch
                )

        def load(requests, seed):
            g = torch.Generator(device="cuda").manual_seed(seed)
            step = cases(requests, seed)
            hidden.copy_(torch.randn(hidden.shape, device="cuda", generator=g))
            for n in per_step:
                getattr(batch, n).copy_(step[0][n])
            for layer, c in zip(layers, step):
                for n, t in layer.state.items():
                    t[: c[n].shape[0]].copy_(c[n])
                # Not zeros, so that no two scores tie.
                layer.state["compressed"].normal_(generator=g)
            return [{n: t.clone() for n, t in layer.state.items()} for layer in layers]

        def results(seen):
            # Request 0's ring rows take the padded rows' racy stores.
            return [
                dict(
                    {n: t.clone() for n, t in s.items()},
                    raw_k_ring=layer.state["key_state"][RING:].clone(),
                    rope_ring=layer.state["rope_buffer"][RING:].clone(),
                    compressed_keys=layer.state["compressed"][1:].clone(),
                )
                for layer, s in zip(layers, seen)
            ]

        def serial():
            with patch.object(qwen4_exp, "get_is_capture_mode", return_value=False):
                forward()
            return results([layer.seen for layer in layers])

        with patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False):
            load(GRAPH_REQUESTS, 0)
            serial()
            with patch.object(qwen4_exp, "get_is_capture_mode", return_value=True):
                forward()
                torch.cuda.synchronize()
                for layer in layers:
                    layer.calls.clear()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    forward()
            captured = [layer.seen for layer in layers]
            for layer in layers:
                (first_call, first_stream), (second_call, second_stream) = layer.calls
                self.assertEqual((first_call, second_call), ("indexer", "qkv"))
                self.assertEqual(first_stream, stream)
                self.assertNotEqual(second_stream, stream)

            for seed, requests in enumerate((GRAPH_REQUESTS, 17, 9, 1), start=1):
                before = load(requests, seed)
                graph.replay()
                got = results(captured)
                for layer, state in zip(layers, before):
                    for n, t in state.items():
                        layer.state[n].copy_(t)
                want = serial()
                for i, (expected, actual) in enumerate(zip(want, got)):
                    for name, w in expected.items():
                        with self.subTest(requests=requests, layer=i, tensor=name):
                            bits, w = _bits(w)
                            h = actual[name].view(bits)
                            self.assertTrue(torch.equal(w.view(bits), h))


if __name__ == "__main__":
    unittest.main()
