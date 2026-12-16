"""Run independently with python -B -m unittest -v test_peer_path."""
import unittest
import numpy as np
from peer_path import frontier as lp, two_peer_cost, two_peer_margin


class PathTest(unittest.TestCase):
    def test_single_period_negative_hull_self(self):
        y = np.array([[-5., -2., -3.]])
        self.assertAlmostEqual(lp(y[:, :2] - y[:, 2:], budget=0).value, 1)
        self.assertIsNone(lp([[]], budget=0))
        self.assertIsNone(lp([[2., 2.]], [[1., 2.]], budget=0))
        self.assertAlmostEqual(lp([[-2., -1.]], budget=0).value, -1)
        self.assertAlmostEqual(lp([[-2., -1., 0.]], budget=0).value, 0)
        self.assertIsNone(lp([[-2., -1.]], threshold=0))
        # Margin is unchanged if all observed exposures equal the target.
        self.assertAlmostEqual(lp([[-2., -1.]], [[0., 0.]], budget=0).value, -1)

    def test_switching_strict_and_inverse(self):
        g = [[2., -2.], [-2., 2.]]
        for B in (0, .25, .5, 1, 1.2):
            score = 2 * min(B, 1)
            self.assertAlmostEqual(lp(g, budget=B).value, score)
            self.assertAlmostEqual(lp(g, threshold=score).value, min(B, 1))
        self.assertIsNone(lp(g, threshold=2.001))

    def test_interaction_and_hull_boundary(self):
        # Factor-neutral residual score need not enforce exposure matching.
        g, d = np.array([[2., 0.]]), np.array([[1., 0.]])
        self.assertEqual(lp(g, d, budget=0).value, 0)
        self.assertEqual(lp(g-d, budget=0).value, 1)
        self.assertAlmostEqual(lp(g, d, band=.1, budget=0).value, .2)
        self.assertAlmostEqual(lp(g-d, d, band=.1, budget=0).value, .1)
        self.assertAlmostEqual(lp(g, d*1e-9, budget=0).value, 0)
        self.assertAlmostEqual(lp(g, d*0, budget=0).value, 2)

    def test_affine_rotation_residual_and_rank(self):
        rng = np.random.default_rng(404)
        beta = rng.normal(size=(4, 6, 2))
        target = beta.mean(axis=1, keepdims=True)
        D = beta - target
        Y = rng.normal(size=(4, 7))
        G = Y[:, :-1] - Y[:, -1:]
        v = lp(G, D, budget=.8).value
        Q = np.array([[2., -.1], [1.1, 3.]])
        D2 = (beta @ Q + 100) - (target @ Q + 100)
        self.assertAlmostEqual(lp(G, D2, budget=.8).value, v)
        self.assertAlmostEqual(lp(G, np.concatenate((D, D), axis=-1), budget=.8).value, v)
        self.assertAlmostEqual(lp(G*100, D, budget=.8).value, v*100)
        F = rng.normal(size=(4, 2))
        self.assertAlmostEqual(lp(G-np.einsum('tnk,tk->tn',D,F), D, budget=.8).value, v)
        shifted = Y + rng.normal(size=(4,1))
        self.assertAlmostEqual(lp(shifted[:, :-1]-shifted[:, -1:], D, budget=.8).value, v)

    def test_mass_certificate_strict_against_all_subpanels(self):
        for T in range(3, 9):
            I = np.eye(T, T+1)
            G = np.zeros_like(I)
            a = 1 / (T-1)
            d = I - a
            self.assertAlmostEqual(lp(G, d, threshold=0).value, a)
            self.assertIsNone(lp(G, d, budget=.99*a))
            for missing in range(T):
                keep = np.arange(T) != missing
                self.assertAlmostEqual(lp(G[keep], d[keep], threshold=0).value, 0)
            for band in (0, .02, .3):
                self.assertAlmostEqual(lp(G, d, threshold=0, band=band).value,
                                       max(0., T * (a - band) - 1.))

    def test_disjoint_mass_arbitrary_levels(self):
        rng = np.random.default_rng(86)
        for T in range(1, 10):
            I = np.eye(T, T+1)
            a = rng.uniform(size=(T,1))
            for A in (a, 0*a, a*.05, 1 + 0*a):
                self.assertAlmostEqual(lp(I*0, I-A, threshold=0).value,
                                       max(0., A.sum()-1.))

    def test_interval_against_lp(self):
        rng = np.random.default_rng(478)
        for _ in range(50):
            g = rng.integers(-20, 21, (7, 2))
            B = rng.uniform(0, 6)
            self.assertAlmostEqual(two_peer_margin(g, B), lp(g, budget=B).value)
            h = g.max(1).min() - rng.uniform(0, 4)
            self.assertAlmostEqual(two_peer_cost(g, h), lp(g, threshold=h).value)

    def test_finite_price_and_sharp_deterioration(self):
        # Strict relative interior for every nonzero loading design.
        v = np.tile([1., -1.], (3, 1))
        for q in (2, 5, 20, 50):
            d = v/q
            kw = dict(exposure=d, budget=.5)
            self.assertAlmostEqual(lp(v, **kw).value, 0)
            self.assertAlmostEqual(lp(v, d*0., budget=.5).value, 1)
            for radius in (0, .5, 1, 5):
                val = lp(v, **kw, shock_radius=radius).value
                self.assertAlmostEqual(val, max(1-radius/q, 0))
                val2 = lp(v, exposure=3*d, budget=.5, shock_radius=radius/3).value
                self.assertAlmostEqual(val2, val)
            path = [lp(i*d, **kw, shock_radius=.5).value for i in range(q+1)]
            self.assertAlmostEqual(max(np.diff(path)), 1/q)
            self.assertGreaterEqual(q*max(np.diff(path))+1e-8, path[-1]-path[0])

    def test_reject_malformed_data(self):
        for bad in ([], [[np.nan]], [[np.inf]], [[-np.inf]]):
            with self.assertRaises(ValueError):
                lp(bad, budget=.5)
        with self.assertRaises(ValueError):
            lp([[2., 2.]], budget=-1)
        with self.assertRaises(ValueError):
            lp([[2., 2.]], [[0]], budget=.5)


if __name__ == "__main__":
    unittest.main()
