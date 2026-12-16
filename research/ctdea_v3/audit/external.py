"""Independent FRED price-only replication: direct windows and circular bootstrap."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np

SERIES=('SP500','DJIA','NASDAQCOM')
ORDER=('reference_2020_23','check_2024_25','full_descriptive')
HORIZONS=(1,5,21,63,126,252)

def load(path):
    rows={}
    misses={k:[] for k in SERIES}
    with path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            day=row.get('date') or row.get('observation_date')
            if not "2020-01-02" <= day <= "2025-12-31":
                continue
            assert day not in rows
            z=[float(row[k]) if row[k].strip() not in ('','.','NA') else np.nan for k in SERIES]
            if np.isfinite(z).any() and not np.isfinite(z).all():
                for k,v in zip(SERIES,z):
                    if not np.isfinite(v):
                        misses[k].append(day)
            rows[day]=z
    dd=[day for day in sorted(rows) if np.isfinite(rows[day]).all()]
    return np.array(dd),np.array([rows[x] for x in dd]),misses

def windows(r,h):
    return np.lib.stride_tricks.sliding_window_view(r,h,axis=0).sum(-1)/np.sqrt(h)

def stats(z):
    z=z-z.mean(axis=-2,keepdims=True)
    z2=np.sum(z*z,axis=(-1,-2))
    lam=np.linalg.svd(z,compute_uv=False)[...,0]**2
    a=1-lam/z2
    b=1-np.sum(np.sum(z,axis=-1)**2,axis=-1)/(z.shape[-1]*z2)
    return np.stack((a,b),-1)

def runs(path):
    d,p,misses=load(path)
    specs=[(d<"2024-01-01"),(d>="2024-01-01"),np.ones(len(d),dtype=bool)]
    rows={k:{} for k in ('scales','paired','v2_necessary_error')}
    outer=np.random.SeedSequence(16032026).spawn(3)
    counts={}
    for name,mask,seed in zip(ORDER,specs,outer):
        logret=np.diff(np.log(p[mask]),axis=0)
        W={h:windows(logret,h) for h in HORIZONS}
        counts[name]=int(mask.sum())
        for h in HORIZONS:
            x=W[h]
            xx=x-x.mean(0)
            psi,q=stats(x)
            trace=np.mean(np.sum(xx**2,axis=1))
            spread=np.mean([np.var(x[:,i]-x[:,j]) for i,j in itertools.combinations(range(3),2)])
            rows['scales'][(name,int(h))]=(float(psi),float(q),float(trace),float(spread),len(x))
        for lo,hi in ((1,21),(1,63),(21,63),(63,126)):
            a=W[lo][hi-lo:]
            b=W[hi]
            A,B=np.cov(a.T,bias=True),np.cov(b.T,bias=True)
            e=np.linalg.eigvalsh(A-B)[0]
            m=max(0.,-e/2)
            rows['v2_necessary_error'][(name,lo,hi)]=(float(e),float(m),float(m/np.trace(A)),len(b))
        a=W[1][20:]
        b=W[21]
        actual=stats(b)-stats(a)
        n=len(a)
        for L,k in zip((63,42,126),seed.spawn(3)):
            idx0=np.random.default_rng(k).integers(n,size=(1999,(n+L-1)//L))
            draws=[]
            for start in range(0,len(idx0),100):
                idx=(idx0[start:start+100,:,None]+np.arange(L)).reshape(-1,L*idx0.shape[1])[:,:n]%n
                draws.extend(stats(b[idx])-stats(a[idx]))
            draws=np.asarray(draws)
            width=np.quantile(np.abs(draws-actual).max(1),.95,method='higher')
            for i,k in enumerate(['psi','q']):
                rows['paired'][(name,L,k)]=(float(actual[i]),float(actual[i]-width),
                                         float(actual[i]+width),float(draws[:,i].std(ddof=1)))
    return rows,counts,misses

def compare(result,ref):
    schema={'scales':(['sample','h'],['psi','q','trace','mean_pair_log_spread_variance','n_windows']),
            'paired':(['sample','length','metric'],['delta','lo','hi','boot_se']),
            'v2_necessary_error':(['sample','low','high'],['lambda_min','required_error_each',
                'relative_to_trace_low','n'])}
    err=0.;total=0
    for name,rs in result.items():
        key,targets=schema[name]
        with (ref/(name+'.csv')).open(newline='') as f:
            csvrows=list(csv.DictReader(f))
        assert len(csvrows)==len(rs)
        for row in csvrows:
            tok=tuple(int(row[k]) if k in ('h','length','low','high') else row[k] for k in key)
            val=np.array(rs[tok],dtype=float)
            delta=float(np.max(abs(val-np.array([float(row[k]) for k in targets]))))
            err=max(err,delta)
            assert delta<1e-10,(name,tok,delta)
            total+=1
    return {'checked_output_rows':total,'max_magnitude_error':err}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--results',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    rows,counts,miss=runs(a.input)
    result={'observation_counts':counts,'unmatched_sessions':miss,
        'primary':[{'sample':name,'metric':m,'delta':r[0],'lo':r[1],'hi':r[2]}
                  for (name,L,m),r in rows['paired'].items() if L==63],
        'necessary_error_violations':sum(r[1]>1e-10 for r in rows['v2_necessary_error'].values())}
    if a.results:
        result.update(compare(rows,a.results))
    s=json.dumps(result,indent=2)+'\n'
    if a.out:
        a.out.write_text(s)
    print(s,end='')

if __name__=='__main__':
    main()

