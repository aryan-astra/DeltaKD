"""Run these checks in Colab from the directory containing this script."""
import unittest
import numpy as np
from signals import adjust, bias, centered, solve, target, outcome
from capture import encode


class CharTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "prefix:" + messages[0]['content'] + ":reply"

    def __call__(self, text, **kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(input_ids=text, offset_mapping=[(j,j+1) for j in range(len(text))])


class TestTransfer(unittest.TestCase):
    def test_anchors(self):
        for r in range(4):
            options = ['ab','ccc','de','fff']
            inp,pos = encode(CharTokenizer(),dict(options=options,question='A. B?'),r)
            for i,(letter,first,last) in enumerate(pos):
                self.assertEqual(inp[letter], 'ABCD'[i])
                self.assertEqual(inp[first:last+1],options[(r+i)%4])

    def test_position_removal(self):
        original = np.array([0.,4.,2.,1.])
        b = np.array([-3.,1.,2.,0.])
        mat = np.array([[original+np.roll(b,r) for r in range(4)]])
        np.testing.assert_allclose(bias(mat),b+original.mean())
        out = adjust(mat, bias(mat))
        np.testing.assert_allclose(out,centered(np.tile(original,(1,4,1))))
        np.testing.assert_allclose(target(mat),target(out))

    def test_rotation_equivariance(self):
        rng = np.random.default_rng(42)
        x = centered(rng.normal(size=(20,4,4,5)))
        y = centered(rng.normal(size=(20,1,4,2))).mean(1)
        w = solve(x,y,4,.1)
        z = solve(np.roll(x,2,axis=2),np.roll(y,2,axis=1),4,.1)
        np.testing.assert_allclose(w,z,atol=1e-6)
        self.assertTrue(np.allclose(w,solve(x,y,4,.1,np.ones(20))))

    def test_ridge_and_consistency(self):
        x = np.arange(16).reshape(1,4,4,1) / 10
        y = np.ones((1,4))
        w = solve(x,y,1,.01)
        expected = x.mean()/((x**2).mean()+.01)
        self.assertAlmostEqual(w.item(),expected,places=5)
        self.assertLess(solve(x,y,10,.01).item(),w.item())

    def test_count_questions(self):
        pred = np.eye(4)[[[2,2,2,2],[1,0,0,0]]]
        stats = outcome(pred,np.array([2,0]))
        np.testing.assert_allclose(stats,[.875,.5,.5,1.])


if __name__=='__main__':
    unittest.main()
