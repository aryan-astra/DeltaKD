import unittest
from importlib.util import find_spec

AVAILABLE = find_spec("numpy") is not None and find_spec("safetensors") is not None
if AVAILABLE:
    import numpy as np

    from scripts.contract_gate import active, decide


@unittest.skipUnless(AVAILABLE, "Full contract checks use the dependencies in CONTRACTS.md")
class TestGate(unittest.TestCase):
    def test_clipped_correction_cannot_change_skips(self):
        config = dict(lex=[3., 0.7], head=[-1., 2.], threshold=0.4, weight=0.1)
        lex = np.linspace(-10., 10., 10000)
        gate = active(lex, config)
        self.assertTrue(gate.any() and (~gate).any())
        for value in (-1e6, -5., 0., 23., 1e6):
            full = decide(lex, np.full_like(lex, value), config)
            self.assertTrue(np.array_equal(
                full, decide(lex, np.where(gate, value, config["head"][0]), config)))

    def test_inclusive_bound(self):
        cfg = dict(lex=[0., 1.], head=[0., 1.], threshold=0., weight=0.5)
        self.assertEqual(active(np.array([-3., -2., 0., 2., 3.]), cfg).tolist(),
                         [False, True, True, True, False])
