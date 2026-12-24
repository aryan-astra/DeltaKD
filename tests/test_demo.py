import unittest
from importlib.util import find_spec

AVAILABLE = find_spec("numpy") is not None and find_spec("safetensors") is not None
if AVAILABLE:
    from scripts.contract_demo import fixed_batches


@unittest.skipUnless(AVAILABLE, "Full contract checks use the dependencies in CONTRACTS.md")
class BatchTest(unittest.TestCase):
    def test_shapes(self):
        lengths = [28, 96, 150, 1024, 24, 32] * 50
        seen = set()
        for width, real, batch in fixed_batches(lengths):
            self.assertEqual(len(batch), min(32, 5120 // width))
            self.assertEqual(batch[:len(real)], real)
            for i in real:
                self.assertNotIn(i, seen)
                seen.add(i)
                self.assertTrue(width - 32 < lengths[i] <= width)
        self.assertEqual(len(seen), len(lengths))
        self.assertEqual(list(fixed_batches([])), [])
        with self.assertRaises(ValueError):
            list(fixed_batches([1025]))
