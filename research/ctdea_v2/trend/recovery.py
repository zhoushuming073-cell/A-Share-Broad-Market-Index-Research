"""Primal lower witnesses and conservative continuum dual upper expressions.

LP solves on a finite grid. The interpolation-error bound is analytic, evaluated
in float; this file is not interval arithmetic or a statistical procedure.
"""
import numpy as np
from scipy.optimize import linprog


def g(nodes,h):
    return np.mean(np.asarray(nodes)[None,:]**np.arange(h)[:,None],axis=0)


def modulus(horizons,R,eps,M=4096):
    if horizons[0]!=1 or not 0 < R < 1 or len(horizons)<2 or eps<0:
        raise ValueError('Require normalized C1, at least one more horizon, and 0<R<1')
    xx=np.r_[np.linspace(0,R,M+1),1.]
    n=len(xx)
    value=np.r_[np.zeros(n-1),1.]
    z=np.array([g(xx,h) for h in horizons[1:]])
    diff=np.c_[z,-z]
    equal=np.vstack((np.r_[np.ones(n),np.zeros(n)],np.r_[np.zeros(n),np.ones(n)]))
    rhs=np.ones(2)
    c=np.r_[-value,value]
    if eps==0:
        sol=linprog(c,A_eq=np.vstack((equal,diff)),b_eq=np.r_[rhs,np.zeros(len(z))],method='highs')
        a=-sol.eqlin.marginals[2:] if sol.success else None
    else:
        sol=linprog(c,A_eq=equal,b_eq=rhs,A_ub=np.r_[diff,-diff],
                    b_ub=np.full(2*len(z),2*eps),method='highs')
        a=(-sol.ineqlin.marginals[:len(z)]+sol.ineqlin.marginals[len(z):]) if sol.success else None
    if not sol.success:
        raise RuntimeError(sol.message)
    point=sol.x[:n]-sol.x[n:]
    vals=value-a@z
    scale_2deriv=0.
    for coef,h in zip(a,horizons[1:]):
        j=np.arange(2,h)
        scale_2deriv+=abs(coef)*(j*(j-1)*R**(j-2)).sum()/h
    # At each point inside each cell, the error vs linear interpolation
    # is <= max |p''| times step^2/8. No interpolation across isolated 1.
    slack=scale_2deriv*(R/M)**2/8
    osc=vals.max()-vals.min()
    hi=min(1.,osc+2*slack+2*eps*np.abs(a).sum())
    lo=-sol.fun
    err=float(np.max(np.abs(z@point)))
    if hi < lo-1e-8 or err>2*eps+1e-8:
        raise ArithmeticError('Primal/dual check failed')
    return dict(grid_primal=lo,dual_upper=hi,gap=hi-lo,max_mismatch=err,
                max_mass_error=float(np.max(np.abs(equal@sol.x-rhs))),
                noise_price=float(np.abs(a).sum()),interpolation_slack=slack,
                a=a.tolist(),positive=[(float(xx[i]),float(sol.x[i])) for i in np.flatnonzero(sol.x[:n])],
                negative=[(float(xx[i]),float(sol.x[n+i])) for i in np.flatnonzero(sol.x[n:])])


def cheb_width(N,R):
    """Maximum ambiguous permanent *mass* among N-return Gaussian laws."""
    if N == 1:
        return 1.
    if R==0:
        return 0.
    # 2/(1+cosh((N-1) acosh(2/R-1))) = sech^2(z/2), overflow-safe.
    logq=(N-1)*np.arccosh(2/R-1)
    u=np.exp(-logq)
    return 4*u/(1+u)**2


def witnesses(N,R):
    """Two laws at the exact Chebyshev gap; moderate N numerical witness.

    The Lagrange coefficients are obtained by the barycentric formula for
    Chebyshev-Lobatto nodes. n=N-1, ordering runs from +1 to -1.
    """
    if not (N>=1 and 0<R<1):
        raise ValueError()
    if N==1:
        return np.array([0.,1.]),np.array([0.,1.]),np.array([1.,0.])
    y=np.cos(np.pi*np.arange(N)/(N-1))
    t=2/R-1
    b=(-1.)**np.arange(N)
    b[[0,-1]]*=.5
    ell=b/(t-y)
    # Use the exact known absolute total of the weights and their sign,
    # rather than an exponentially small denominator via cancellation.
    c=ell/np.abs(ell).sum()
    width=cheb_width(N,R)
    # σ = width*δ_1 − width*sum(ell_i δ_i); here c=ell/T_n.
    mag=(2-width)*c
    return np.r_[(R/2)*(y+1),1.], np.r_[np.maximum(-mag,0.),width], np.r_[np.maximum(mag,0.),0.]
