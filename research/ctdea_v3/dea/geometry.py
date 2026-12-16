"""V3 Dynamic exposure geometry. These are benchmark weights, not orders."""
from itertools import product
import numpy as np
from scipy.optimize import linprog


def solve(c, A, b, C, d, bounds, *, allow_empty=True):
    lp = linprog(c, A_ub=A or None, b_ub=b or None,
                 A_eq=C or None, b_eq=d or None, bounds=bounds,
                 method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                           "dual_feasibility_tolerance": 1e-9})
    if allow_empty and lp.status == 2:
        return None
    if not lp.success:
        raise ArithmeticError(lp.message)
    if ((A and np.max(np.asarray(A) @ lp.x-b) > 1e-7) or
        (C and np.max(np.abs(np.asarray(C) @ lp.x-d)) > 1e-7)):
        raise ArithmeticError("invalid witness")
    return lp.x


def make_path(T, n, B, p=1, previous=None):
    pairs = [(t,j) for t in range(T) if t or previous is not None for j in range(n)]
    N = T*n+len(pairs)+p
    A,b,C,d = [],[],[],[]
    for t in range(T):
        row = np.zeros(N)
        row[t*n:(t+1)*n] = 1
        C.append(row)
        d.append(1.)
    for k,(t,j) in enumerate(pairs):
        row=np.zeros(N)
        row[t*n+j]=1
        if t:
            row[(t-1)*n+j]=-1
        for sign in (-1,1):
            rr = row*sign
            rr[T*n+k]=-1
            A.append(rr)
            b.append(0. if t else sign*previous[j])
    if pairs:
        row = np.zeros(N)
        row[T*n:T*n+len(pairs)] = 1
        A.append(row)
        b.append(2*B)
    return N,A,b,C,d


def normalized(D):
    scale = float(np.max(np.abs(D)))
    return (D if scale == 0 else D/scale), scale


def exposure_rows(D, N, ray=None):
    C = []
    T,n = D.shape
    for t in range(T):
        row = np.zeros(N)
        row[t*n:(t+1)*n]=D[t]
        if ray is not None:
            row[-1]=-ray[t]
        C.append(row)
    return C


def pair_radial(D, B, tol=1e-10):
    """Two-peer exact-radius bracket by a two-state max-path recursion.

    Returns (lower, upper) in beta units, or None when center infeasible.
    Finite-width brackets are numerical certificates if arithmetic is exact.
    """
    c=D[:,0]-D[:,1]
    zero=(c==0)
    if np.any(zero & (D[:,1]!=0)):
        return None
    x=np.divide(-D[:,1],c,out=np.zeros_like(c),where=~zero)
    x0=x[~zero]
    if np.any((x0 < -tol) | (x0 > 1+tol)) or np.abs(np.diff(x0)).sum()>B+tol:
        return None
    if np.any(zero):
        return 0.,0.
    rbox=max(0.,float(min(np.min(np.max(D,axis=1)),-np.max(np.min(D,axis=1)))))
    if rbox==0:
        return 0.,0.
    def worst_cost(r):
        q = np.column_stack((x-r/np.abs(c), x+r/np.abs(c)))
        dp = np.zeros(2)
        for t in range(1,len(c)):
            dp=np.max(dp[:,None]+np.abs(q[t-1,:,None]-q[t,None,:]),axis=0)
        return float(np.max(dp))
    if worst_cost(rbox)<=B+tol:
        return rbox,rbox
    lo,hi=0.,rbox
    for _ in range(100):
        if hi-lo<=tol:
            break
        mid=(lo+hi)/2
        if worst_cost(mid)<=B:
            lo=mid
        else:
            hi=mid
    return lo,hi


def radius(D, budget, G=None):
    """Exact radius or None. If G supplied also hard signed margin."""
    T,n = D.shape
    D0,sc = normalized(D)
    N,A,b,C,d = make_path(T,n,budget)
    objective = np.zeros(N)
    objective[-1] = -1
    Cd = C+exposure_rows(D0,N)
    dd = d+[0.]*T
    if G is None:
        if solve(objective,A,b,Cd,dd,[(0,None)]*(N-1)+[(0,0)]) is None:
            return None,None
        margin=None
    else:
        Ag=[]
        for t in range(T):
            row=np.zeros(N)
            row[t*n:(t+1)*n]=-G[t]
            row[-1]=1
            Ag.append(row)
        p = solve(objective,A+Ag,b+[0.]*T,Cd,dd,
                  [(0,None)]*(N-1)+[(None,None)])
        if p is None:
            return None,None
        margin=float(p[-1])
    if sc == 0 or (budget == 0 and
        np.linalg.matrix_rank(D0-D0[:,[0]], tol=1e-9)<T):
        return 0.,margin
    if any(np.min(row)>=0 or np.max(row)<=0 for row in D0):
        return 0.,margin
    best=float("inf")
    for s in product((-1,1),repeat=T):
        ws = solve(objective,A,b,C+exposure_rows(D0,N,s),dd,
                   [(0,None)]*N,allow_empty=False)
        best=min(best,max(0.,float(ws[-1])*sc))
    return best,margin


def allocate(g,D,budget,previous,mode):
    """Decision at current block origin, no future observations."""
    n=len(g)
    if mode=="equal":
        return np.ones(n)/n
    N,A,b,C,d = make_path(1,n,budget,previous=previous)
    cost=np.zeros(N)
    cost[:n]=-g
    D0,sc=normalized(D)
    if mode=="exact":
        row=np.zeros(N)
        row[:n]=D0
        C.append(row)
        d.append(0.)
    if mode=="band":
        for s in [-1,1]:
            row=np.zeros(N)
            row[:n]=s*D0
            A.append(row)
            b.append(.01/sc if sc else 0.)
    if mode=="soft":
        for s in [-1,1]:
            row=np.zeros(N)
            row[:n]=s*D0
            row[-1]=-1
            A.append(row)
            b.append(0.)
        cost[-1]=.05*sc
    p = solve(cost,A,b,C,d,[(0,None)]*N)
    return None if p is None else p[:n]
