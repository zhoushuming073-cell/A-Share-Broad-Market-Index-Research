import unittest
from itertools import product
import numpy as np
import pandas as pd
from geometry import radius, allocate, pair_radial
from study import epochs, precommit, stress


def analytic_pair(D,B):
    c=D[:,0]-D[:,1]
    x=-D[:,1]/c
    if any((x<0)|(x>1)) or np.abs(np.diff(x)).sum()>B+1e-10:
        return None
    ret=min(np.min(np.maximum(*D.T)),np.min(-np.minimum(*D.T)))
    T=len(c)
    for s in product((-1,1),repeat=T-1):
        # Stack inequalities s' Δ (x + inv(c) η) <= B.
        # Max over η in radius-r sup ball adds r times l1 norm.
        sup=np.abs(np.diff(np.r_[0,s,0])/c).sum()
        if sup:
            ret=min(ret,(B-np.dot(s,np.diff(x)))/sup)
    return ret


class Geometry(unittest.TestCase):
    def test_formula(self):
        rng=np.random.default_rng(1382)
        for k in range(100):
            T=int(rng.integers(2,5))
            D=rng.uniform(-.5,.5,(T,2))
            if k%2==0:
                D[:,0]=abs(D[:,0]); D[:,1]=-abs(D[:,1])
            B=float(rng.uniform(0,T-1))
            got=radius(D,B)[0]
            exp=analytic_pair(D,B)
            br=pair_radial(D,B)
            if exp is None:
                self.assertIsNone(got)
                self.assertIsNone(br)
            else:
                self.assertAlmostEqual(got,exp,places=8)
                self.assertTrue(br[0]-1e-8<=exp<=br[1]+1e-8)

    def test_rank_switch_and_degenerate(self):
        for B,expected in ((0.,0.),(.5,.25),(2.,1.)):
            r,z=radius(np.array([[1.,-1.],[1.,-1.],[1.,-1.]]),B,np.ones((3,2)))
            self.assertAlmostEqual(r,expected)
            self.assertAlmostEqual(z,1.)
        self.assertEqual(radius(np.zeros((3,2)),.5)[0],0)
        self.assertIsNone(radius(np.array([[0.,1.],[-1.,0.],[0.,1.]]),.5)[0])
        self.assertEqual(radius(np.array([[0.,1.],[0.,1.],[0.,1.]]),.5)[0],0)

    def test_allocator(self):
        prev=np.array([.5,.5])
        g=np.array([.01,.0])
        d=np.array([.2,-.1])
        self.assertIsNone(allocate(g,d,.1,prev,"exact"))
        np.testing.assert_allclose(allocate(g,d,.3,prev,"exact"),[1/3,2/3])
        np.testing.assert_allclose(allocate(g,d,.1,prev,"raw"),[.6,.4])
        np.testing.assert_allclose(allocate(g,d,.3,prev,"soft"),[1/3,2/3])
        np.testing.assert_allclose(allocate(g,d,.2,prev,"band"),[.11/.3,1-.11/.3])

    def test_precommit_future_labels_are_not_fit_inputs(self):
        rng = np.random.default_rng(75)
        train=rng.normal(0,.015,(126,4))
        test = rng.normal(0,.015,(21,4))
        b=np.array([.99,1.,1.02])
        ep=[(train,test,b,b,b) for i in range(3)]
        c1=precommit(ep,1,np.array([0,2]))
        c2=precommit([(tr,te*-2,q,r,s+.029) for tr,te,q,r,s in ep],1,np.array([0,2]))
        for d1,d2 in zip(c1,c2):
            for m in d1:
                if d1[m] is None:
                    self.assertIsNone(d2[m])
                else:
                    self.assertEqual(d1[m]["allocated_motion"],d2[m]["allocated_motion"])
                    self.assertEqual(d1[m]["lag_abs_beta"],d2[m]["lag_abs_beta"])

    def test_windows_forward(self):
        dates=pd.bdate_range("2021-01-01","2025-12-31")
        rng=np.random.default_rng(3532)
        daily=rng.normal(0,.01,(len(dates),4))
        ep=list(epochs(daily,dates))
        self.assertEqual(ep[0][0],"diagnostic_2022_23")
        self.assertEqual(ep[-1][0],"holdout_2024_25")
        self.assertTrue(all(early[2]<late[1] for early,late in zip(ep,ep[1:])))
        index=int(dates.searchsorted("2022-01-01"))
        tr,ts,*_=ep[0][3][0]
        np.testing.assert_allclose(tr,daily[index-126:index])
        np.testing.assert_allclose(ts,daily[index:index+21])


if __name__=="__main__":
    unittest.main()
