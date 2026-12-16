"""Offline diagnostic code for V2. No market data or external interfaces."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Limits:
    lower: float
    upper: float
    fixed: float

    @property
    def center(self):
        return (self.lower + self.upper) / 2

    @property
    def radius(self):
        return (self.upper - self.lower) / 2


def zero_sum_limits(T, a, R, B):
    """Exact zero-sum uniform-box disjoint-peer family."""
    if not (isinstance(T, int) and T >= 2 and np.isfinite([a,R,B]).all()
            and a > 0 and R >= 0 and 0 <= B <= T-1):
        raise ValueError("need T>=2, finite a>0, R>=0, 0<=B<=T-1")
    x = a * (1+B) / T
    m = T // 2
    root = min(x, 2*x-R) if T % 2 == 0 else min(
        x, (T*x-m*R)/(m+1), (T*x-m*R)/m
    )
    return Limits(min(a-R, root), x, x-R)


def zero_sum_vertices(T, R):
    m = T // 2
    for neg in combinations(range(T), m):
        remain = set(range(T)).difference(neg)
        for pos in combinations(sorted(remain), m):
            z = np.zeros(T)
            z[list(neg)], z[list(pos)] = -R, R
            yield z


def witness(a, h, s):
    """Construct a minimal-motion path for one realized lawful shock."""
    s = np.asarray(s, dtype=float)
    T = len(s)
    low = np.maximum((h-s)/a, 0.0)
    if low.max() > 1 + 1e-9:
        return None
    low = np.minimum(low,1.)
    w = np.zeros(T+1)
    # Pre-fund earliest deadlines; coordinate T is a slack identity.
    for t in range(T):
        w[t] = min(low[t],max(0.0,1-w.sum()))
    w[-1] = max(0.0, 1-w.sum())
    path = []
    for t in range(T):
        need = max(0.0, low[t]-w[t])
        for j in range(t):
            take = min(w[j],need)
            w[j] -= take
            w[t] += take
            need -= take
        if need > 2e-9:
            raise ArithmeticError("failed to transfer prefunded mass")
        path.append(w.copy())
    return np.asarray(path)


def reference_upper(G, B, *, shock_range=None, loadings=None):
    """Reference return-envelope LP. If shock_range is set, maximize over
    jointly zero-sum date offsets too. Uses a full +/- absolute-value encoding.
    """
    G=np.asarray(G,dtype=float)
    if not (G.ndim==2 and min(G.shape)>0 and np.isfinite(G).all()
            and math.isfinite(B) and B>=0):
        raise ValueError("invalid panel or budget")
    T,n=G.shape
    if loadings is not None:
        loadings=np.asarray(loadings,dtype=float)
        if loadings.shape!=G.shape or not np.isfinite(loadings).all():
            raise ValueError("invalid loadings")
    base=T*n+(T-1)*n
    m=base+T+1 if shock_range is not None else base+1
    A,b,C,d=[],[],[],[]
    for t in range(T):
        row=np.zeros(m)
        row[t*n:(t+1)*n]=1
        C.append(row)
        d.append(1)
        if loadings is not None:
            row=np.zeros(m)
            row[t*n:(t+1)*n]=loadings[t]
            C.append(row)
            d.append(0)
        row=np.zeros(m)
        row[t*n:(t+1)*n]=-G[t]
        if shock_range is not None:
            row[base+t]=-1
        row[-1]=1
        A.append(row)
        b.append(0)
        if t>0:
            for j in range(n):
                for sign in (-1.,1.):
                    row=np.zeros(m)
                    row[t*n+j],row[(t-1)*n+j]=sign,-sign
                    row[T*n+(t-1)*n+j]=-1
                    A.append(row)
                    b.append(0)
    row=np.zeros(m)
    row[T*n:base]=1
    A.append(row)
    b.append(2*B)
    bounds=[(0,None)]*base
    if shock_range is not None:
        row=np.zeros(m)
        row[base:-1]=1
        C.append(row)
        d.append(0)
        bounds.extend([(-shock_range,shock_range)]*T)
    cost=np.zeros(m)
    cost[-1]=-1
    sol=linprog(cost,A,b,C,d,bounds=bounds+[(None,None)],method='highs')
    if not sol.success:
        raise ArithmeticError(sol.message)
    return float(-sol.fun)


def constrained_recovery(lower, upper, edges):
    """Finite scalar optimal recovery under local symmetry/stability promises.

    Edge triples (i,j,c) mean |score[i]-score[j]| <= c on the admissible
    observation graph. Returns radius, a midpoint extension, and a witness
    ordered pair. No artificial edge crosses an inadmissible node.
    """
    lo,hi=np.asarray(lower,float),np.asarray(upper,float)
    if (lo.ndim!=1 or not len(lo) or hi.shape!=lo.shape or not
         np.isfinite([lo,hi]).all() or np.any(lo>hi)):
        raise ValueError("invalid intervals")
    n=len(lo)
    dist=np.full((n,n),np.inf)
    np.fill_diagonal(dist,0.)
    for i,j,c in edges:
        if not 0<=i<n or not 0<=j<n or not math.isfinite(c) or c<0:
            raise ValueError("invalid edge")
        dist[i,j]=dist[j,i]=min(dist[i,j],c)
    for k in range(n):
        dist=np.minimum(dist,dist[:,[k]]+dist[[k],:])
    pair_gap=hi[:,None]-lo[None,:]-dist
    ij=np.unravel_index(np.argmax(pair_gap),pair_gap.shape)
    radius=float(pair_gap[ij]/2)
    bottom=np.max(hi[None,:]-radius-dist,axis=1)
    top=np.min(lo[None,:]+radius+dist,axis=1)
    return radius,(bottom+top)/2,tuple(map(int,ij))
