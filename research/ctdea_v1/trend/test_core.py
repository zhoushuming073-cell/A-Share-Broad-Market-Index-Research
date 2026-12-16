"""Deterministic algebra and implementation checks; run from trend/."""
import unittest
import numpy as np

from core import (H, g, windows, cov, paired, paired_cov, shape, difference,
                  bootstrap, identify)
from empirical import decomposition


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(77)
        self.r = self.rng.normal(size=(121,4))

    def test_window_definition(self):
        z = windows(self.r,H)
        ref = np.array([self.r[i:i+H].sum(0)/np.sqrt(H)
                        for i in range(101)])
        np.testing.assert_allclose(z,ref,atol=1e-13)

    def test_literal_bootstrap(self):
        z = paired(self.r)
        for k in (21,50,63):
            s = self.rng.integers(len(z),size=(37,(len(z)+k-1)//k))
            a = bootstrap(z,self.rng,len(s),k,s)
            b = []
            for row in s:
                ind = (row[:,None]+np.arange(k)).ravel()[:len(z)]%len(z)
                b.append(difference(paired_cov(z[ind])))
            np.testing.assert_allclose(a,b,atol=1e-13)

    def test_scale_drift_permutation(self):
        a = paired_cov(paired(self.r))
        b = paired_cov(paired(self.r[:,::-1]*.7 + np.arange(4)))
        np.testing.assert_allclose(shape(a),shape(b),atol=1e-13)

    def test_attribution(self):
        aq = sum(t['contribution_q'] for t in decomposition(self.r))
        self.assertAlmostEqual(aq, difference(paired_cov(paired(self.r)))[1])

    def test_shape_and_spread(self):
        c = cov(self.r)
        psi,q = shape(c)
        self.assertGreaterEqual(q,psi)
        self.assertGreaterEqual(psi,0)
        spread = np.array([np.var(self.r[:,i]-self.r[:,j])
                           for i in range(4) for j in range(i)])
        self.assertAlmostEqual(spread.mean(),2*np.trace(c)*q/3)
        np.testing.assert_allclose(shape(np.ones((4,4))),[0,0],atol=1e-14)
        v = np.arange(1.,5.)
        self.assertGreater(shape(np.outer(v,v))[1],0)

    def test_sharp_interval_singular(self):
        # Known solution: D singular, U singular; nontrivial minimum rank.
        q,_ = np.linalg.qr(self.rng.normal(size=(4,4)))
        B = q @ np.diag([2.,1.,0.,0.]) @ q.T
        A = q @ np.diag([0.,0.,1.,0.]) @ q.T
        a,b = g(0),g(.8)
        c1,ch = B+A,B+g(.5)*A
        res,L,U = identify(c1,ch,.8)
        self.assertEqual(res['min_rank'],2)
        self.assertFalse(res['equal_possible'])
        for k in (0,.2,.5,1.):
            beta = B + k*(U-B)
            A0 = (b*(c1-beta)-(ch-beta))/(b-a)
            AR = ((ch-beta)-a*(c1-beta))/(b-a)
            self.assertGreater(np.linalg.eigvalsh(A0)[0],-1e-10)
            self.assertGreater(np.linalg.eigvalsh(AR)[0],-1e-10)
            np.testing.assert_allclose(beta+A0+AR,c1,atol=1e-10)
            np.testing.assert_allclose(beta+a*A0+b*AR,ch,atol=1e-10)

    def test_equal_direction(self):
        x = np.ones((4,4))
        self.assertTrue(identify(x,x,.7)[0]['equal_possible'])
        pos = np.diag([1.,0.,0.,0.])
        res = identify(pos,pos,.7)[0]
        self.assertEqual(res['min_rank'],1)
        self.assertFalse(res['equal_possible'])
        # Zero permanent covariance is not a positive common trend.
        res = identify(np.eye(4),np.eye(4)/H,.7)[0]
        self.assertEqual(res['min_rank'],0)
        self.assertFalse(res['equal_possible'])

    def test_repair_bounds(self):
        for _ in range(50):
            y = self.rng.normal(size=(4,3)); A = y@y.T
            B = np.ones((4,4))
            c1,ch = B+A,B+g(.6)*A
            e,f = self.rng.normal(size=(2,4,4))*.05
            e,f = e+e.T,f+f.T
            r = identify(c1+e,ch+f,.8)[0]
            d = max(np.linalg.norm(e,2),np.linalg.norm(f,2))
            self.assertLessEqual(r['lower_equal_error']*np.trace(c1+e),d+1e-10)

    def test_impossible(self):
        a = np.eye(4)
        for b in (2*a,a*.01):
            res = identify(a,b,.9)[0]
            self.assertFalse(res['feasible'])
            self.assertIsNone(res['min_rank'])
            self.assertGreater(res['lower_error'],0)


if __name__ == '__main__':
    unittest.main()
