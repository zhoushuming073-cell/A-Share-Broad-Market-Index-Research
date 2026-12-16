import unittest
import math
import numpy as np
from matrix import covariances, interval, Incompatible, gaussian_temporal_covariance
from recovery import cheb_width, witnesses, modulus, g


class TrendV2(unittest.TestCase):
    def test_v1_two_horizon(self):
        B = np.diag([1.,.2])
        A = np.array([[1.,.5],[.5,1.]])
        C = covariances([B,A],[1.,.4],2)
        L,U = interval(C,.7)
        D=C[0]-C[1]
        np.testing.assert_allclose(U,C[0]-D/.5,atol=1e-13)
        np.testing.assert_allclose(L,C[0]-D/(1-g(np.array([.7]),2)[0]),atol=1e-13)

    def test_odd_and_even_and_singular(self):
        r=np.random.default_rng(1234)
        R=.8
        for p in (1,3,4):
            basis,_=np.linalg.qr(r.normal(size=(p,p)))
            for H in (1,2,3,4,5,6,7):
                k=max(1,p-1)
                def psd():
                    v=basis[:,:k] @ r.normal(size=(k,k))
                    return v@v.T
                mats=[psd() for _ in range(8)]
                C=covariances(mats,np.r_[1.,np.linspace(.0,R,7)],H)
                L,U=interval(C,R)
                self.assertGreaterEqual(np.linalg.eigvalsh(U-mats[0])[0],-1e-9)
                if L is not None:
                    self.assertGreaterEqual(np.linalg.eigvalsh(mats[0]-L)[0],-1e-9)

    def test_upper_and_lower_endpoints_sharp_for_witness(self):
        R=.7
        for H in range(2,7):
            nodes, mu, nu = witnesses(H,R)
            C1=covariances(mu[:,None,None],nodes,H)
            C0=covariances(nu[:,None,None],nodes,H)
            lo,hi=interval(C1,R)
            # Interval includes both extremal populations and no pair is wider.
            self.assertAlmostEqual(float(hi[0,0]),cheb_width(H,R),places=8)
            self.assertAlmostEqual(max(0.,float(lo[0,0])),0.,places=8)
            np.testing.assert_allclose(C0,C1,atol=1e-12)

    def test_bivariate_finite_gaussian_law_and_different_ranks(self):
        R=.95
        for size in (1,2,3,9,21):
            nodes, a, b=witnesses(size,R)
            v1=np.diag([1.,0.]);v2=np.diag([0.,1.])
            ca=covariances([*(v2*i for i in a),v1],[*nodes,1.],size)
            cb=covariances([*(v2*i for i in b),v1],[*nodes,1.],size)
            ra=gaussian_temporal_covariance(ca)
            rb=gaussian_temporal_covariance(cb)
            np.testing.assert_allclose(ra,rb,atol=1e-12)
            self.assertGreater(np.linalg.eigvalsh(ra)[0],0.)
            self.assertEqual(np.linalg.matrix_rank(v1),1)
            self.assertEqual(np.linalg.matrix_rank(v1+a[-1]*v2),2)

    def test_rank_one_robust_neutrality(self):
        L,U=interval(np.stack([np.eye(4),.8*np.eye(4)]),.8)
        for d in np.random.default_rng(77).normal(size=(20,4)):
            v=U@d
            B=np.outer(v,v)/(d@v)
            self.assertGreaterEqual(np.linalg.eigvalsh(B-L)[0],-1e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(U-B)[0],-1e-12)
            self.assertEqual(np.linalg.matrix_rank(B),1)
            self.assertAlmostEqual(d@B@d,d@U@d)

    def test_infeasible_outside_adjustable_span(self):
        for moments in ([1.,.7,.2],[1.,1.2,1.4]):
            c=(np.cumsum(moments)/np.arange(1,4))[:,None,None]
            with self.assertRaises(Incompatible):
                interval(c,.7)

    def test_one_horizon_exact_modulus(self):
        for h in (2,5,21):
            for R in (.70,.995):
                for e in (0.,.001,.01):
                    x=modulus([1,h],R,e,61)
                    a,b=g(np.array([0.,R]),h)
                    truth=min(1.,(b-a+2*e)/(1-a))
                    self.assertAlmostEqual(truth,x['grid_primal'],places=9)
                    self.assertGreaterEqual(x['dual_upper']+1e-10,truth)

    def test_chebyshev_positive_and_sharp(self):
        for N in (1,2,3,5,8,14,22):
            for R in (.7,.95,.995):
                z,a,b=witnesses(N,R)
                self.assertAlmostEqual(a.sum(),1.)
                self.assertAlmostEqual(b.sum(),1.)
                self.assertAlmostEqual(a[-1],cheb_width(N,R))
                V=z[:,None]**np.arange(N)
                np.testing.assert_allclose(a@V,b@V,atol=1e-13)
        self.assertTrue(cheb_width(63,.7)<cheb_width(21,.7)<cheb_width(2,.7))


if __name__=='__main__':
    unittest.main()
