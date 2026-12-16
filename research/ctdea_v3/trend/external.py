"""V1 shape methods on new geography + V2 monotonicity repair diagnostics."""
import argparse
import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
HORIZONS=(1,5,21,63,126,252)
PAIR_LIST=((1,21),(1,63),(21,63),(63,126))
CODES=["SP500","DJIA","NASDAQCOM"]


def analysis(infile,core_path,out):
    sys.path.insert(0,str(core_path.resolve()))
    from core import windows,cov,shape,paired,bands
    f=pd.read_csv(infile,index_col='date',parse_dates=['date'])
    if (f.columns.tolist()!=CODES or not f.index.is_unique or not f.index.is_monotonic_increasing
            or f.isna().any().any() or (f<=0).any().any()
            or f.index[0].strftime("%Y-%m-%d")!="2020-01-02"
            or f.index[-1].strftime("%Y-%m-%d")!="2025-12-31"):
        raise ValueError("Unexpected index source or incomplete strict date panel")
    tables={k:[] for k in ("scales","paired","v2_necessary_error")}
    subsets={"reference_2020_23":f.loc[:"2023-12-31"],
             "check_2024_25":f.loc["2024-01-01":],
             "full_descriptive":f}
    st=np.random.SeedSequence(16032026).spawn(len(subsets))
    for (name,x),rep in zip(subsets.items(),st):
        r=np.diff(np.log(x.to_numpy()),axis=0)
        if len(r)<400:
            raise ValueError("Subsample too short")
        z=paired(r)
        z0=cov(z[:,0])
        z1=cov(z[:,1])
        starts=rep.spawn(3)
        for k,seed in zip((63,42,126),starts):
            d,w,se=bands(z,np.random.default_rng(seed),1999,k)
            for j,metric in enumerate(("psi","q")):
                tables['paired'].append(dict(sample=name,metric=metric,length=k,n=len(z),
                    daily=shape(z0)[j],h21=shape(z1)[j],delta=d[j],boot_se=se[j],
                    lo=d[j]-w,hi=d[j]+w,nominal_joint_radius=w))
        for h in HORIZONS:
            c=cov(windows(r,h))
            psi,qs=shape(c)
            tr=np.trace(c)
            tables['scales'].append(dict(sample=name,h=h,first=str(x.index[0].date()),
                last=str(x.index[-1].date()),n_close=len(x),n_windows=len(r)-h+1,
                n_disjoint_max=len(r)//h,psi=psi,q=qs,trace=tr,
                mean_pair_log_spread_variance=2*tr*qs/(len(c)-1)))
        for low,high in PAIR_LIST:
            a=cov(windows(r,low)[high-low:])
            b=cov(windows(r,high))
            d=np.linalg.eigvalsh(a-b)
            miss=max(0.,-d[0]/2)
            tables['v2_necessary_error'].append(dict(sample=name,low=low,high=high,
                n=len(r)-high+1,lambda_min=d[0],trace_low=np.trace(a),
                required_error_each=miss,relative_to_trace_low=miss/np.trace(a)))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False,float_format="%.12g")
    print(pd.DataFrame(tables['paired']).query("length==63").to_string(index=False))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--input',type=Path,required=True)
    a.add_argument('--out',type=Path,default=HERE/'results')
    a.add_argument('--v1-core',type=Path,default=HERE.parents[1]/'ctdea_v1/trend')
    a.add_argument('--allow-revision',action='store_true')
    q=a.parse_args()
    src=HERE.parent/"SOURCES.json"
    if src.exists() and not q.allow_revision:
        pinned=json.loads(src.read_text())["indices"]["selected_canonical_sha256"]
        if hashlib.sha256(q.input.read_bytes()).hexdigest()!=pinned:
            raise ValueError("Unpinned/revised index input. Pass --allow-revision only explicitly.")
    analysis(q.input,q.v1_core,q.out)


if __name__=='__main__':
    main()
