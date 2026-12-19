"""GPU environment math tests. These use tiny CPU tensors and no model downloads."""

import math
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "requires the experiment dependencies")
class ObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from deltakd import experiment
        cls.module = experiment

    def test_edit_geometry(self):
        x, y = [1., 0.], [0., 1.]
        h = torch.tensor([x, y, x, y, x, y, x, x, x, y, y, x, x, x, x, x], requires_grad=True)
        relative = self.module.relative_effect(h)
        expected = torch.tensor([0., 1., math.sqrt(2.), 0.])
        torch.testing.assert_close(relative, expected)
        # Scaling individual hidden states cannot affect unit-state geometry.
        scaled = h * torch.arange(1, 17).reshape(-1, 1)
        torch.testing.assert_close(self.module.relative_effect(scaled), expected)
        relative.sum().backward()
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_semantic_alignment_and_gradients(self):
        first = torch.tensor([[4., -4.], [4., -4.], [-2., 1.], [-2., 1.]])
        aligned = torch.cat([first, first.flip(-1)])
        fn = self.module.aligned_js
        self.assertAlmostEqual(float(fn(aligned)), 0., places=6)
        wrong = torch.cat([first, first]).requires_grad_()
        loss = fn(wrong)
        self.assertGreater(float(loss.detach()), 0.)
        self.assertLessEqual(float(loss.detach()), 4 * math.log(2))
        loss.backward()
        self.assertTrue(torch.isfinite(wrong.grad).all())
        self.assertGreater(wrong.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(fn(wrong * 10000)))

    def test_matched_permutation_and_corrupt_pair(self):
        from deltakd.robust_inputs import swap
        from deltakd.robust_data import generate
        rows = [r for r in generate() if r["split"] == "train"]
        views = [swap(r) if i % 8 >= 4 else r for i, r in enumerate(rows)]
        blocks = list(self.module.paired_blocks(views, True))
        self.assertEqual(len(blocks), 288)
        for seed in (17, 42, 73):
            permutation = self.module.shuffle_pairs(views, blocks, seed)
            self.assertEqual(sorted(permutation), list(range(len(blocks))))
            for i, j in enumerate(permutation):
                self.assertNotEqual(i, j)
                for k in (0, 4):
                    a, b = views[blocks[i][k]], views[blocks[j][k]]
                    self.assertEqual((a["field"], a["family"], a["gold"]),
                                     (b["field"], b["family"], b["gold"]))
        views[4] = rows[4]
        with self.assertRaises(ValueError):
            list(self.module.paired_blocks(views, True))
