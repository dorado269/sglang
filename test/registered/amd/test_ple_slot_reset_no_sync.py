"""Clearing the PLE state of newly allocated slots must not wait for the device."""

import unittest

import torch

from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPLESlotReset(CustomTestCase):
    def test_reset_clears_only_the_named_slots_without_a_sync(self):
        """A prefill of fresh prompts clears their slots while the step before it still
        runs; a synchronous copy there holds the host until that step ends."""
        conv = ShortConvPool(
            size=8,
            state_shape=(16, 3),
            layer_ids=[1, 2],
            dtype=torch.bfloat16,
            device="cuda",
        )
        ngram = NGramPool(size=8, context_len=2, eos_token_id=7, device="cuda")
        conv.conv_state.fill_(1)
        ngram.context.fill_(1)
        slots = [5, 2, 3]
        indices = torch.tensor(slots, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            conv.reset_slots(indices)
            ngram.reset_slots(indices)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        expected_conv = torch.ones_like(conv.conv_state)
        expected_conv[:, slots] = 0
        expected_ngram = torch.ones_like(ngram.context)
        expected_ngram[slots] = 7
        self.assertTrue(torch.equal(conv.conv_state, expected_conv))
        self.assertTrue(torch.equal(ngram.context, expected_ngram))


if __name__ == "__main__":
    unittest.main()
