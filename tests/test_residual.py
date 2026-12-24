import unittest
from importlib.util import find_spec

AVAILABLE = find_spec("numpy") is not None and find_spec("safetensors") is not None
if AVAILABLE:
    import numpy as np

    from deltakd.contract_residual import pairs, residual, normalize


@unittest.skipUnless(AVAILABLE, "Full contract checks use the dependencies in CONTRACTS.md")
class TestDifference(unittest.TestCase):
    def test_identifiable(self):
        x = np.array([1.0, -1, 3, 4, -4])
        d = residual(5 + 4*x + x**2, x)
        self.assertAlmostEqual(d @ x, 0)
        self.assertAlmostEqual(d.sum(), 0)
        self.assertGreater(np.linalg.norm(d), 0)

    def test_pair_orientation(self):
        self.assertEqual(pairs(np.array([1, 2, 5, 2])).tolist(), [-1, 3])
        with self.assertRaises(ValueError):
            pairs(np.arange(5))
        self.assertAlmostEqual(np.linalg.norm(normalize(np.array([[4., 3.]]))), 1)
