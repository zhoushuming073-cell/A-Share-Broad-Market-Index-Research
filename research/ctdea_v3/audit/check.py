"""Independent CTDEA V3 clean-room check: two-peer geometry, lagged forecasts, aggregate audit."""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

COHORTS = {"CSI300": ("510300", "510310", "510330"), "CSI500": ("510500", "510510", "512500")}
BETAS = {"CSI300": ("CSI300", "000300", "idx300", "csi300"),
         "CSI500": ("CSI500", "000905", "idx500", "csi500")}
BUDGETS = (0., .5, 2.)


def crease(D, budget, tol=1e-11):
    """Return (center, radius, required turnover) using a scalar-path identity."""
    D = np.asarray(D, dtype=float)
    right, slope = D[:,1], D[:,0]-D[:,1]
    free = np.abs(slope)<=tol
    if np.any((right>tol)&free) or np.any((right < -tol)&free):
        return None,None,None
    w = -right[~free]/slope[~free]
    if np.any(w>1+tol) or np.any(w<-tol):
        return None,None,None
    wp = np.clip(w,0,1)
    TV = float(np.abs(np.diff(wp)).sum())
    if TV>budget+tol:
        return None,None,TV
    if np.any(free):
        p=np.flatnonzero(~free)
        x=np.interp(range(len(D)),p,wp) if len(p) else np.full(len(D),.5)
        return x,0.,TV
    r=max(0.,float(np.min(np.maximum(D.min(axis=1),-D.max(axis=1))*-1)))
    for direction in itertools.product((-1,1), repeat=len(D)-1):
        s=np.array(direction)
        m=np.diff(np.r_[0,s,0])/-slope
        den=np.abs(m).sum()
        if den:
            r=min(r,max(0.,float(budget-s@np.diff(wp))/den))
    return wp,r,TV


def reference_ray(D,B,sign):
    """Alternative direct scalar LP with absolute movements, independent of public code."""
    T=len(D); n=2*T
    obj=np.zeros(n);obj[-1]=-1.
    equality=np.zeros((T,n));equality[:,-1]=-np.asarray(sign)
    equality[np.arange(T),np.arange(T)]=D[:,0]-D[:,1]
    ine=np.zeros((2*(T-1)+1,n))
    for t in range(1,T):
        for j,s in enumerate((-1,1)):
            k=2*(t-1)+j
            ine[k,t]=s
            ine[k,t-1]=-s
            ine[k,T+t-1]=-1
    ine[-1,T:-1]=1
    sol=linprog(obj,A_ub=ine,b_ub=np.r_[np.zeros(2*(T-1)),B],A_eq=equality,b_eq=-D[:,1],
                bounds=[(0,1)]*T+[(0,None)]*T,method='highs')
    return float(-sol.fun) if sol.success else None


def sanity():
    rng=np.random.default_rng(20261216)
    err=0.;n=0;interior=0
    matrices=[]
    for T in (2,3,4):
        for i in range(10):
            m=rng.uniform(-1,1,size=(T,2))
            m[:6:2]*=-1
            if i%2:
                m[:,0] = abs(m[:,0])+.2
                m[:,1] = -abs(m[:,1])-.2
            matrices.append((m,(0.,.5,float(T-1))))
    matrices.append((np.array([[1.,-1.],[0.,0.],[4.,-1.]]),(0.,.1,1.)))
    matrices.append((np.array([[1.,-1.],[.1,.1],[4.,-1.]]),(0.,.1,1.)))
    for D,Bs in matrices:
        for B in Bs:
            _,rad,_=crease(D,B)
            allray=[reference_ray(D,B,sgn) for sgn in itertools.product((-1,1),repeat=len(D))]
            finite=all(s is not None for s in allray)
            assert (rad is not None)==finite
            if finite:
                err=max(err,abs(rad-min(allray)))
                interior+=int(rad>1e-9)
            n+=len(allray)
    assert err<1e-8
    return {'independent_ray_lps': n,'interior_cases':interior,'radius_max_abs_error':err}


def series(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        rs=list(csv.DictReader(f))
    names=set(rs[0])
    dn=next(i for i in ('date','Date','日期') if i in names)
    dates=np.array([np.datetime64(r[dn][:10]) for r in rs])
    assert np.all(np.diff(dates)>np.timedelta64(0,'D'))
    canon={}
    for key,choices in BETAS.items():
        handle=next(x for x in choices if x in names)
        canon[key]=[float(v[handle]) for v in rs]
    for handles in COHORTS.values():
        for h in handles:
            canon[h]=[float(v[h]) for v in rs]
    close=np.column_stack(list(canon.values()))
    assert np.isfinite(close).all() and np.all(close>0)
    return dates, {c:close[:,i] for i,c in enumerate(canon)}


def beta(z,y):
    x=z-z.mean()
    return x @ y / (x@x)


def min_width(D,w_prev,remaining,rule,forecast):
    """Direct 1D prospective optimizer and independent deterministic tie handling."""
    L=max(0.,w_prev-remaining); H=min(1.,w_prev+remaining)
    d0,d1=D
    c=d0-d1
    if rule=='equal':
        return .5
    if rule in ('exact','band'):
        rho=0. if rule=='exact' else .01
        if abs(c)<1e-13:
            if abs(d1)>rho+1e-13:
                return None
        else:
            roots=sorted([(-rho-d1)/c,(rho-d1)/c])
            L=max(L,roots[0]); H=min(H,roots[1])
            if H<L-1e-11:
                return None
    candidate=[L,H,np.clip(w_prev,L,H)]
    if rule=='soft' and abs(c)>1e-13:
        candidate.append(np.clip(-d1/c,L,H))
    def value(x):
        return x*forecast[0]+(1-x)*forecast[1]-(.05*abs(c*x+d1) if rule=='soft' else 0.)
    hi=max(value(x) for x in candidate)
    return float(min((x for x in candidate if value(x)>=hi-1e-12),key=lambda x:abs(x-w_prev)))


def panel(path,proxy,unit_fix=False):
    dates,data=series(path)
    if unit_fix:
        for symbol,first_new,r in [('510310','2024-09-23',.49977589),('510500','2022-08-29',1.14539)]:
            data[symbol]=data[symbol].copy()
            data[symbol][dates>=np.datetime64(first_new)]*=r
    d=dates[1:]
    in_eval=np.flatnonzero((d>=np.datetime64("2022-01-01"))&(d<=np.datetime64("2025-12-31")))
    first,last=int(in_eval[0]),int(in_eval[-1])
    starts=list(range(first,last-20,21))
    starts=starts[:len(starts)//3*3]
    assert first>=126
    group_counts={}
    rows=[]
    out=[]
    for group, tickers in COHORTS.items():
        z=data[group][1:]/data[group][:-1]-1
        if proxy=='common':
            z=np.mean([data[g][1:]/data[g][:-1]-1 for g in COHORTS],axis=0)
        p=np.column_stack([data[tk] for tk in tickers])
        ret=p[1:]/p[:-1]-1
        for i in range(0,len(starts),3):
            b=starts[i:i+3]
            label='early' if d[b[0]]<np.datetime64("2024-01-01") else 'late'
            for targ,tk in enumerate(tickers):
                peer=[m for m in range(3) if m!=targ]
                diff=ret[:,peer]-ret[:,[targ]]
                fit=lambda t,n: beta(z[t-n:t],diff[t-n:t])
                long=np.array([fit(t,126) for t in b])
                half=np.array([fit(t,63) for t in b])
                prospective=np.array([beta(z[t:t+21],diff[t:t+21]) for t in b])
                r1=np.array([p[t+21]/p[t]-1 for t in b])
                realized=r1[:,peer]-r1[:,[targ]]
                summary=group_counts.setdefault(group+'/'+label,{})
                shocked=float(np.max(abs(long-half)))
                for B in BUDGETS:
                    a,rad,tv=crease(long,B)
                    _,orad,_=crease(prospective,B)
                    f,srad,stv=crease(half,B)
                    item=summary.setdefault(str(B),{'episodes':0,'exact_feasible':0,'positive_radius':0,
                        'both_feasible':0,'radius_gt_perturbation':0,'all_dates_hull':0,'max_full_radius':0.})
                    item['episodes']+=1
                    item['all_dates_hull']+=int(np.all((long.min(1)<=1e-11)&(long.max(1)>=-1e-11)))
                    item['exact_feasible']+=int(rad is not None)
                    item['positive_radius']+=int(rad is not None and rad>1e-11)
                    item['radius_gt_perturbation']+=int(rad is not None and rad>shocked)
                    item['both_feasible']+=int(rad is not None and srad is not None)
                    item['max_full_radius']=max(item['max_full_radius'],rad or 0.)
                    score=lambda x: 1e4*min(x*realized[:,0]+(1-x)*realized[:,1]) if x is not None else None
                    rows.append({'group':group,'label':label,'first':str(d[b[0]]),'ticker':tk,'B':B,
                                 'r':rad,'r63':srad,'r_real':orad,'tv':tv,'perturbation':shocked,
                                 'score':score(a),'score63':score(f)})
                bag={}
                for mode in ('equal','unmatched','exact','soft','band'):
                    prev=.5;spent=0.
                    for j,t in enumerate(b):
                        learn=21*diff[t-126:t].mean(0)
                        prior=spent
                        w=min_width(long[j],prev,.5-spent,mode,learn)
                        if w is not None:
                            spent+=abs(w-prev); prev=w
                            val=w*realized[j,0]+(1-w)*realized[j,1]
                            asset_path=np.cumprod(1+ret[t:t+21,peer],axis=0)
                            wealth=np.r_[1.,w*asset_path[:,0]+(1-w)*asset_path[:,1]]
                            later=wealth[1:]/wealth[:-1]-1
                            resid=beta(z[t:t+21],later-ret[t:t+21,targ])
                        else:
                            val=resid=None
                        out.append({'group':group,'label':label,'first':str(d[t]),'ticker':tk,'mode':mode,
                                    'weight':w,'spent':spent,'gap':val,'beta_gap':resid,
                                    'lag_beta_gap':None if w is None else w*long[j,0]+(1-w)*long[j,1],
                                    'motion':spent-prior})
    return {'SHA256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'close_rows':len(dates),'first':str(dates[0]),'last':str(dates[-1]),
            'anchor_type':proxy,'share_count_corrected':unit_fix,'evaluation_episodes':len(starts)//3,'block_start_dates':[str(d[i]) for i in starts],
            'same_mandate_aggregates':group_counts},rows,out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--panel',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--share-count-corrected',action='store_true')
    p.add_argument('--proxy',choices=('mandate','common'),default='mandate')
    p.add_argument('--scratch-diagnostics',type=Path,
        help='Private working comparative rows only; do not distribute vendor-derived daily paths.')
    a=p.parse_args()
    res=sanity()
    if a.panel:
        rr,diagnostic,forward=panel(a.panel,a.proxy,a.share_count_corrected)
        res.update(rr)
        if a.scratch_diagnostics:
            a.scratch_diagnostics.write_text(json.dumps({'geometry':diagnostic,'forward':forward})+'\n')
    payload=json.dumps(res,indent=2)+'\n'
    if a.out:
        a.out.write_text(payload)
    print(payload,end='')


if __name__=='__main__':
    main()

