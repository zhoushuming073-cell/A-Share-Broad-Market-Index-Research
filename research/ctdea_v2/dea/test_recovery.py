"""Independent replay: python -B -m unittest -v test_recovery."""
import unittest
from itertools import product
import numpy as np
from scipy.optimize import linprog
from recovery import (zero_sum_limits,zero_sum_vertices,witness,
                      reference_upper, constrained_recovery)


class RecoveryV2(unittest.TestCase):
    def test_even_and_odd_vertex_lp(self):
        for T in range(2,7):
            G=np.eye(T)
            for R in (0., .2, .55, .9, 1.2):
                Z=tuple(zero_sum_vertices(T,R))
                for B in (0.,(T-1)/4,(T-1)/2,T-1.):
                    k=zero_sum_limits(T,1,R,B)
                    self.assertAlmostEqual(k.fixed,reference_upper(G-R,B))
                    self.assertAlmostEqual(k.upper,reference_upper(G,B,shock_range=R))
                    # Each permutation of extreme shocks is tested for both low and high
                    # B; for other budgets rotation of the chosen representative suffices.
                    check=Z if B in (0.,T-1.) else (Z[0],Z[-1])
                    self.assertAlmostEqual(k.lower,min(reference_upper(G+z[:,None],B)
                                                       for z in check))
                    self.assertAlmostEqual(
                        k.radius,max(abs(k.center-k.lower),abs(k.center-k.upper)))

    def test_feasibility_witness_arbitrary_s(self):
        rng=np.random.default_rng(72311)
        for _ in range(120):
            T=int(rng.integers(2,13))
            a=float(rng.uniform(.1,6))
            s=rng.uniform(-3,3,size=T)
            h=float(rng.uniform(-4,min(s)+a))
            w=witness(a,h,s)
            self.assertIsNotNone(w)
            np.testing.assert_allclose(w.sum(1),1,atol=1e-9)
            self.assertGreaterEqual(float(w.min()),-1e-9)
            self.assertGreaterEqual(float((a*np.diag(w[:,:T])+s).min()),h-1e-9)
            self.assertAlmostEqual(np.abs(np.diff(w,axis=0)).sum()/2,
                                   max(0,np.maximum((h-s)/a,0).sum()-1))
        self.assertIsNone(witness(1,2,np.array([0.,0.])))

    def test_interior_shocks_and_nonmonotonic_identification(self):
        rng=np.random.default_rng(295)
        T,a,R=4,1.,.6
        prior=zero_sum_limits(T,a,R,0)
        mid=zero_sum_limits(T,a,R,1)
        post=zero_sum_limits(T,a,R,3)
        np.testing.assert_allclose([prior.radius,mid.radius,post.radius],[.175,.05,.3])
        for _ in range(30):
            s=rng.uniform(-R,R,T)
            s-=s.mean()
            s*=min(1,R/max(abs(s)))
            B=float(rng.uniform(0,T-1))
            z=zero_sum_limits(T,a,R,B)
            s_point=reference_upper(np.eye(T)+s[:,None],B)
            self.assertTrue(z.lower-1e-8<=s_point<=z.upper+1e-8)

    def test_graph_exact_recovery_and_lp_crosscheck(self):
        r,z,ij=constrained_recovery([0,.4,.8],[.2,.6,1],[(0,1,.15),(1,2,.15)])
        self.assertAlmostEqual(r,.35)
        self.assertEqual(ij,(2,0))
        np.testing.assert_allclose(z,[.35,.5,.65],atol=1e-9)
        rng=np.random.default_rng(173)
        for k in range(60):
            n=int(rng.integers(2,13))
            lo=rng.uniform(-2,2,n)
            hi=lo+rng.uniform(0,1,n)
            edges=[(i,j,float(rng.choice([0,.05,.2,.5])))
                   for i in range(n) for j in range(i+1,n) if rng.uniform()<.3]
            r,z,ij=constrained_recovery(lo,hi,edges)
            A,b=[],[]
            for i in range(n):
                row=np.zeros(n+1)
                row[i],row[-1]=-1,-1
                A.append(row)
                b.append(-hi[i])
                row=np.zeros(n+1)
                row[i],row[-1]=1,-1
                A.append(row)
                b.append(lo[i])
            for i,j,c in edges:
                row=np.zeros(n+1)
                row[i],row[j]=1,-1
                A.extend([row,-row])
                b.extend([c,c])
                self.assertLessEqual(abs(z[i]-z[j]),c+1e-8)
            self.assertLessEqual(float(max(max(hi-z),max(z-lo))),r+1e-8)
            cost=np.zeros(n+1)
            cost[-1]=1
            opt=linprog(cost,A,b,bounds=[(None,None)]*n+[(0,None)],method="highs")
            self.assertTrue(opt.success)
            self.assertAlmostEqual(opt.fun,r)

    def test_sharp_conditioned_loading_stability(self):
        a=2.0
        for T in range(1,5):
            for r in (.05,.5,2.):
                corner=np.array(list(product((-r,r),repeat=T))).T
                D=np.column_stack([np.zeros(T),corner])
                G=np.full_like(D,-a)
                G[:,0]=a
                for B in sorted(set((0.,(T-1)/2,T-1.))):
                    self.assertAlmostEqual(reference_upper(G,B,loadings=D),a)
                    for eps in (0.,r/10,r,3*r):
                        Db=D.copy()
                        Db[:,0]=eps
                        self.assertAlmostEqual(
                            reference_upper(G,B,loadings=Db),
                            a-2*a*eps/(r+eps))

    def test_reject_incorrect_domain(self):
        for B in (-.1,4,float("nan")):
            self.assertRaises(ValueError,zero_sum_limits,4,1.,.6,B)
        self.assertRaises(ValueError,constrained_recovery,[1.,0.],[.0,.1],[])


if __name__ == "__main__":
    unittest.main()
