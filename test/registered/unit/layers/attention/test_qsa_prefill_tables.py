"""The host-built tables of a QSA prefill against the device operations they stand for."""

import unittest

import torch

from sglang.srt.layers.attention.qsa.metadata import (
    build_pending_ring_slots,
    build_qsa_row_ranges,
)
from sglang.srt.layers.attention.qsa.prefill_tables import build_qsa_prefill_tables
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
    _extend_token_to_batch_idx,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

RATIO, RING = 4, 8


def _tables(prefixes, extends, slot_table, req_pool_indices):
    return build_qsa_prefill_tables(
        sequence_lengths=[p + e for p, e in zip(prefixes, extends)],
        extend_lengths=extends,
        req_pool_indices=req_pool_indices,
        token_slot_table=slot_table,
        compress_ratio=RATIO,
        ring_size=RING,
    )


class TestQSAPrefillTables(CustomTestCase):
    def test_tables_equal_the_device_built_metadata(self):
        for prefixes, extends in (
            ([0], [1]),
            ([0], [3]),
            ([64], [4]),
            ([0], [257]),
            # a request without a full group, one that ends on a group, an empty one
            ([0, 128, 64, 0], [2, 64, 0, 71]),
            ([64, 0, 192, 64, 0], [5, 6, 7, 8, 9]),
        ):
            with self.subTest(prefixes=prefixes, extends=extends):
                n = len(extends)
                lengths = torch.tensor([p + e for p, e in zip(prefixes, extends)])
                extend = torch.tensor(extends)
                prefix = lengths - extend
                req_pool_indices = torch.randperm(20)[:n] + 1
                slot_table = torch.randint(
                    1, 1 << 20, (n, int(lengths.max())), dtype=torch.int32
                )
                got = _tables(prefixes, extends, slot_table, req_pool_indices)

                rows = _extend_token_to_batch_idx(extend, extends, n, "cpu")
                positions = torch.cat(
                    [torch.arange(p, p + e) for p, e in zip(prefixes, extends)]
                )
                starts, ends, compressed_cu = build_qsa_row_ranges(
                    lengths, positions, rows, RATIO
                )
                row_token_starts = extend.cumsum(0) - extend
                plan = QwenSparseAttnBackend._qsa_write_plan(
                    token_slot_table=slot_table,
                    start_blocks=prefix // RATIO,
                    end_blocks=lengths // RATIO,
                    capacity=len(positions) // RATIO + n,
                    compress_ratio=RATIO,
                    row_token_starts=row_token_starts,
                    prefix_lens=prefix,
                )
                # The device plan has a shape-derived size; its tail is padding.
                groups = int((lengths // RATIO - prefix // RATIO).sum())
                locs, group_ends, group_rows, member_rows = (x[:groups] for x in plan)
                expected = dict(
                    cu_seqlens=torch.cat([extend.new_zeros(1), extend.cumsum(0)]),
                    compressed_cu_seqlens=compressed_cu,
                    token_to_batch_idx=rows,
                    row_sequence_lengths=lengths[rows.long()],
                    row_starts=starts,
                    row_ends=ends,
                    row_lengths=ends - starts,
                    group_locs=member_rows[:, None] + torch.arange(RATIO),
                    write_locs=locs,
                    group_end_positions=group_ends,
                    group_sequence_ids=group_rows,
                    member_rows=member_rows,
                    pending_ring_slots=build_pending_ring_slots(
                        token_to_batch_idx=rows,
                        req_pool_indices=req_pool_indices,
                        sequence_lengths=lengths,
                        logical_positions=positions,
                        compress_ratio=RATIO,
                        ring_size=RING,
                        is_extend=True,
                    ),
                )
                self.assertEqual(set(expected), set(got.__struct_fields__))
                for name, want in expected.items():
                    self.assertEqual(
                        getattr(got, name).tolist(), want.tolist(), msg=name
                    )

    def test_a_prefix_inside_a_group_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not aligned"):
            _tables([6], [10], torch.ones(1, 16, dtype=torch.int32), torch.tensor([1]))


if __name__ == "__main__":
    unittest.main()
