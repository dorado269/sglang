"""The order in which L2TransferEngine loads layers and reports them done."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

INDICES = torch.tensor([0])


def _submit(transfers, num_layers):
    """The copies and layer completions of a load, in submission order."""
    log = []

    def transfer(name, layers, before_layers):
        def loader():
            return lambda *args, **kwargs: log.append((name, args[3]))

        return L2Transfer(
            host_pool=SimpleNamespace(
                make_host_to_device_layer_loader=loader, layer_num=len(layers)
            ),
            device_pool=None,
            host_indices=INDICES,
            device_indices=INDICES,
            layer_mapper={layer: i for i, layer in enumerate(layers)}.get,
            before_layers=before_layers,
        )

    @contextmanager
    def submission(transfers, *args):
        yield transfers, None

    engine = SimpleNamespace(
        _submission=submission,
        _h2d_on_current_stream=False,
        host_to_device_stream=None,
        io_backend="kernel",
    )
    L2TransferEngine.submit_host_to_device(
        engine,
        [transfer(*args) for args in transfers],
        transfer_layer_id_max=num_layers,
        on_layer_done=lambda layer: log.append(("done", layer)),
    )
    return log


class TestL2TransferLoadOrder(CustomTestCase):
    def test_state_is_complete_before_the_first_kv_layer(self):
        """A forward copies the whole restored state before its first layer. It must not
        wait for the KV of the layers in between, and each layer's completion must still
        come after everything that layer holds."""
        log = _submit([("kv", (1, 3), False), ("state", (0, 2), True)], num_layers=4)
        self.assertEqual(
            log,
            [
                ("state", 0),
                ("state", 1),
                ("done", 0),
                ("done", 2),
                ("kv", 0),
                ("done", 1),
                ("kv", 1),
                ("done", 3),
            ],
        )

    def test_the_last_layer_completes_last(self):
        """Its completion stands for the whole transfer, also where it holds only state."""
        for transfers in (
            [("kv", (0, 1), False), ("state", (2, 3), True)],
            [("state", (0, 1, 2, 3), True)],
            [("kv", (0, 1, 2), False), ("state", (3,), True)],
        ):
            with self.subTest(transfers=transfers):
                log = _submit(transfers, num_layers=4)
                self.assertEqual(log[-1], ("done", 3))
                self.assertEqual(
                    sorted(layer for name, layer in log if name == "done"), [0, 1, 2, 3]
                )

    def test_layer_by_layer_without_such_a_transfer(self):
        log = _submit([("kv", (0, 1), False), ("state", (1,), False)], num_layers=2)
        self.assertEqual(
            log, [("kv", 0), ("done", 0), ("kv", 1), ("state", 0), ("done", 1)]
        )


if __name__ == "__main__":
    unittest.main()
