"""Independent CTDEA V2 cross-check. No statistics, private data, or author fitter used."""
from __future__ import annotations
import argparse
import csv
from fractions import Fraction
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

HORIZONS = {"consecutive5": (1,2,3,4,5), "market_horizons": (1,5,21,63,126,252)}

def gp(x, h):
    return Fraction(1) if x == 1 else (1-x**h) / ((1-x)*h)

def solve_rat(rows, values, initial):
    n = len(initial)
    a = [list(row)+[v] for row,v in zip(rows, values)]
    pivots = []
    for j in range(n):
        candidates = [i for i in range(len(pivots),len(a)) if a[i][j]]
        if not candidates:
            continue
        k = len(pivots)
        i = max(candidates,key=lambda i: abs(a[i][j]))
        a[k],a[i] = a[i],a[k]
        pivot = a[k][j]
        a[k] = [y/pivot for y in a[k]]
        for i in range(len(a)):
            if i != k and a[i][j]:
                u = a[i][j]
                a[i] = [l-u*r for l,r in zip(a[i],a[k])]
        pivots.append(j)
    if any(any(row) for row in a[len(pivots):]):
        raise ValueError("inconsistent rational equations")
    x = list(initial)
    for i,j in enumerate(pivots):
        x[j] = a[i][-1] - sum(a[i][k]*x[k] for k in range(n) if k not in pivots)
    assert all(sum(c*b for c,b in zip(row,x))==y for row,y in zip(rows,values))
    return x

def archived_witnesses():
    """Rationally reconstruct each finite-grid witness from its floating support."""
    path = HERE.parent/'trend'/'results'/'witnesses.json'
    out = []
    F = Fraction
    for key,rec in json.loads(path.read_text()).items():
        name, R, eps = key.split(':')
        r,e = F(R),F(eps)
        horizon = HORIZONS[name]
        plus,minus = rec['positive'],rec['negative']
        combo = plus+minus
        knots = [F(1) if s==1 else r*F(round(s/float(r)*4096),4096) for s,_ in combo]
        assert all(k==1 or 0<=k<=r for k in knots)
        coeff = [+1]*len(plus)+[-1]*len(minus)
        rows = [[F(i==j) for j in coeff] for i in (+1,-1)]
        targets = [F(1)]*2
        guess = [F(str(y)) for _,y in combo]
        z = [[c*gp(k,h) for k,c in zip(knots,coeff)] for h in horizon[1:]]
        for row in z:
            v = sum(c*b for c,b in zip(row,guess))
            if not e or abs(abs(v)-2*e)<F('1e-10'):
                targets.append(2*e if v>=0 else -2*e)
                rows.append(row)
        try:
            x = solve_rat(rows,targets,guess)
        except ValueError:
            # A numerically degenerate zero-objective LP row can be replaced
            # by the exact zero-gap witness consisting of identical unit masses.
            if rec['grid_primal'] != 0:
                raise
            c = Fraction(1)
            assert all(c*gp(r,h)-c*gp(r,h)==0 for h in horizon)
            out.append((key,0.))
            continue
        assert min(x)>=0
        assert all(abs(sum(c*b for c,b in zip(row,x)))<=2*e for row in z)
        exact = sum(c*b for c,b,k in zip(coeff,x,knots) if k==1)
        move = abs(float(exact)-rec['grid_primal'])
        assert move < 2e-9,(key,move)
        # Evaluate the continuum dual's reported inequality independently at off-grid nodes.
        nodes=np.r_[np.linspace(0,float(r),8193),1.0]
        g=np.array([(1-nodes[:-1]**h)/(h*(1-nodes[:-1])) for h in horizon[1:]])
        coeffs=np.asarray(rec['a'])
        vals=np.r_[-coeffs@g,1-coeffs.sum()]
        dual_sample=float(np.ptp(vals)+2*float(e)*abs(coeffs).sum())
        assert min(1,dual_sample)<=rec['dual_upper']+1e-8
        assert rec['dual_upper']+1e-8>=float(exact)
        out.append((key,move))
    return len(out),max(m for _,m in out)

def strict_irregular_witness():
    """One rigorous inequality at R=.7, epsilon=0 even if floating point reports zero."""
    K=[Fraction(7*i,50) for i in range(6)]
    W=solve_rat([[gp(x,h) for x in K] for h in HORIZONS['market_horizons']],
                [Fraction(1)]*6,[Fraction(0)]*6)
    assert any(w<0 for w in W) and any(w>0 for w in W) and sum(W)==1
    delta=1/sum(w for w in W if w>0)
    lo = (delta*10**60)//1
    assert lo > 0
    return float(delta), str(lo)+"/10^60"

def check_matrices():
    from trend.matrix import interval, Incompatible, gaussian_temporal_covariance
    rng=np.random.default_rng(261216)
    count=0; bad=0; max_err=0.
    for p,H,natoms in itertools.product((1,2,3),(2,3,4,5),(1,4)):
        for _ in range(10):
            R=.45
            xs=np.r_[np.sort(rng.uniform(0,R,natoms)),1.]
            A=rng.normal(size=(natoms+1,p,p))
            A=A@A.transpose(0,2,1)
            if natoms==1:
                A[0] = A[0,:,0,None]@A[0,None,0,:]
            moments=np.einsum('ka,aij->kij', xs**np.arange(H)[:,None],A)
            C=np.cumsum(moments,axis=0)/np.arange(1,H+1)[:,None,None]
            lo,hi=interval(C,R)
            def psd(Q):
                return np.linalg.eigvalsh(Q)[0]>-2e-7
            def in_interval(B):
                return psd(B) and psd(B-lo) and psd(hi-B)
            def blocks(ss,a):
                return np.concatenate([np.concatenate([ss[i+j] for j in range(a)],axis=1)
                                       for i in range(a)],axis=0)
            def pencils(B):
                S=moments-B
                r=(H-1)//2
                if H%2==0:
                    return [blocks(S[1:],r+1),blocks(R*S[:-1]-S[1:],r+1)]
                return [blocks(S,r+1),blocks(R*S[1:-1]-S[2:],r)]
            assert psd(hi) and psd(hi-lo) and all(psd(q) for q in pencils(hi))
            assert in_interval(A[-1]) and all(psd(q) for q in pencils(A[-1]))
            gg = [[A.sum(0) if i==j else -.5*np.einsum(
                   'a,aij->ij',(1-xs)*xs**(abs(i-j)-1),A)
                   for j in range(H)] for i in range(H)]
            max_err=max(max_err,np.max(abs(gaussian_temporal_covariance(C)-np.block(gg))))
            for aa in [A[-1],hi,.5*(hi+A[-1]),hi+.01*np.eye(p),A[-1]-.05*np.eye(p),A[-1]+.05*np.eye(p),np.zeros((p,p))]:
                f=all(psd(Q) for Q in [aa,*pencils(aa)])
                assert in_interval(aa)==f,(p,H,natoms)
                bad+=not f; count+=1
    I=np.eye(2)
    for bad_c in ([I,1.05*I],[I,.4*I],[I,.75*I,.91*I]):
        try:
            interval(np.array(bad_c),.7)
        except Incompatible:
            pass
        else:
            raise AssertionError("incompatible case accepted")
    assert max_err<1e-10
    return int(count),int(bad),float(max_err)

def check_cheb():
    # independent stable cosh identity and direct polynomial recursion at small order
    from trend.recovery import cheb_width, witnesses, modulus
    import math
    tcount=0; te=0.
    for row in csv.DictReader((HERE.parent/'trend'/'results'/'exact.csv').open()):
        R,N=float(row['R']),int(row['N_returns'])
        q=math.acosh(2/R-1)*(N-1)/2
        ref=1/math.cosh(q)**2
        assert abs(ref/float(row['sharp_worst_case_permanent_mass_gap'])-1)<6e-12
        if N<=10:
            K,pp,pn=witnesses(N,R)
            assert min(pp)>=0 and min(pn)>=0
            # independent covariance via direct AR increment correlation,
            # not horizons or moment conversion.
            lag=np.empty((N,len(K)))
            lag[0]=1
            for n in range(1,N):
                lag[n]=-.5*(1-K)*K**(n-1)
            err=max(abs(lag@(pp-pn)))
            assert err<2e-12
            te=max(te,err); tcount+=1
    cases=0
    for h,R,eps in itertools.product((2,5,21),(.35,.7,.95),(0.,.001,.25)):
        G=lambda rho:(1-rho**h)/(h*(1-rho))
        closed=min(1.,(G(R)-G(0)+2*eps)/(1-G(0)))
        got=modulus([1,h],R,eps,M=64)
        assert abs(closed-got['grid_primal'])<=2e-8
        cases+=1
    return tcount,cases,float(te)

def _native_lp(T,a,B,s):
    """No designated-mass reduction: explicit peer weights and full turnover LP."""
    # indices [all weights, all independent positive steps, epigraph]
    ps=T*T; nu=ps+(T-1)*T
    def new(): return np.zeros(nu+1)
    obj=new(); obj[-1]=-1
    eq=[]; b_eq=[]
    rows=[]; rhs=[]
    for t in range(T):
        r=new();r[t*T:(t+1)*T]=1
        eq.append(r); b_eq.append(1)
        r=new();r[t*T+t]=-a;r[-1]=1
        rows.append(r);rhs.append(s[t])
        if t:
            for j in range(T):
                r=new();r[t*T+j]=1;r[(t-1)*T+j]=-1;r[ps+(t-1)*T+j]=-1
                rows.append(r);rhs.append(0)
    r=new();r[ps:nu]=1
    rows.append(r);rhs.append(B)
    z=linprog(obj,A_eq=eq,b_eq=b_eq,A_ub=rows,b_ub=rhs,
              bounds=[(0,None)]*nu+[(None,None)],method='highs')
    assert z.success,z.message
    return -z.fun

def check_dea():
    # Tight endpoints, even/odd, switching budget, negative score, and singleton.
    rng=np.random.default_rng(261216)
    score_error=0.; n_lp=0; strict_count=0
    for T in (2,3,4,5,6,7):
        m=T//2
        pattern=[1]*m+[-1]*m+([0] if T%2 else [])
        for j in range(10):
            a=float(rng.uniform(.1,1.8)); R=float(rng.uniform(.01,1.1)*a)
            B=float(rng.uniform(0,T-1)); x=a*(1+B)/T
            vertex=np.asarray(pattern,dtype=float)*R; rng.shuffle(vertex)
            if T%2:
                lo=min(a-R,x,(T*x-m*R)/(m+1),(T*x-m*R)/m)
            else:
                lo=min(a-R,x,2*x-R)
            lo2=_native_lp(T,a,B,vertex)
            hi2=_native_lp(T,a,B,np.zeros(T))
            rob2=_native_lp(T,a,B,np.full(T,-R))
            strict_count+=lo2>rob2+1e-10
            for k in range(3):
                shock=(vertex+rng.permutation(vertex))/2
                inside=_native_lp(T,a,B,shock)
                assert lo-1e-9<=inside<=x+1e-9
            score_error=max(score_error,abs(lo-lo2),abs(x-hi2),abs(x-R-rob2))
            n_lp+=6
    assert score_error<2e-10
    return n_lp,int(strict_count),float(score_error)

def main(dest):
    w,we=archived_witnesses()
    irr_lb,rational_floor=strict_irregular_witness()
    matrix,bad,me=check_matrices()
    cheb,one,ce=check_cheb()
    lp,strict,le=check_dea()
    reports=dict(exact_rational_grid_witnesses=w,rational_witness_max_score_deviation=we,
                 strict_irregular_R70_zero_error_lower=irr_lb,
                 strict_irregular_R70_rational_floor=rational_floor,
                 matrix_candidate_checks=matrix,matrix_infeasible_candidates=bad,
                 direct_Gaussian_covariance_max_error=me,
                 strict_Chebyshev_finite_law_witness_checks=cheb,
                 finite_law_covariance_max_difference=ce,one_extra_horizon_checks=one,
                 dynamic_LP_checks=lp,strict_static_recourse_cases=strict,dynamic_endpoint_max_error=le)
    text=json.dumps(reports,indent=2)+'\n'
    if dest:
        dest.write_text(text)
    print(text,end='')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    main(p.parse_args().out)

