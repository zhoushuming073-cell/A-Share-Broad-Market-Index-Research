"""V3 aggregate pilot. Input CSV schema: date, anchor, and named ETF levels."""
from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from geometry import radius, allocate, pair_radial


UNIVERSE = {
    "CSI300": ("510300","510310","510330"),
    "CSI500": ("510500","510510","512500"),
    "SP500": ("SPY","IVV","VOO"),
}
MODES=("equal","raw","exact","band","soft")
MOTION=(0.,.5,2.)
EPS=(.001,.005,.02)
NUM=1e-8


def beta(data):
    x = data[:,0]-data[:,0].mean()
    v = np.dot(x,x)
    if v<1e-12:
        raise ValueError("near-zero anchor return variation")
    return x @ data[:,1:]/v


def goal(day,j,peers):
    x=day[:,1:]
    returns=np.prod(1+x,axis=0)-1
    return returns[peers]-returns[j]


def rank(d):
    v=np.linalg.svd(d-d[:,[0]],compute_uv=False)
    return int(np.sum(v>1e-8))


def epochs(returns, dates):
    i=int(dates.searchsorted("2022-01-01"))
    end=int(dates.searchsorted("2026-01-01"))
    if i<126 or end-i<63:
        raise ValueError("insufficient common rows to execute frozen specification")
    for i0 in range(i,end-62,63):
        segment = "diagnostic_2022_23" if dates[i0].year<2024 else "holdout_2024_25"
        episode=[]
        for start in range(i0,i0+63,21):
            train=returns[start-126:start]
            test=returns[start:start+21]
            episode.append((train,test,beta(train),beta(train[-63:]),beta(test)))
        yield segment,dates[i0],dates[i0+62],episode


def stress(ep,j,peers,B):
    b=np.array([t[2] for t in ep]); d=b[:,peers]-b[:,[j]]
    b2=np.array([t[3] for t in ep]); d2=b2[:,peers]-b2[:,[j]]
    o=np.array([t[4] for t in ep]); do=o[:,peers]-o[:,[j]]
    G=np.array([goal(t[1],j,peers) for t in ep])*1e4
    a=float(np.abs(G).max()); e=float(np.abs(d-d2).max())
    r,z=radius(d,B,G); r2,z2=radius(d2,B,G); ro,_=radius(do,B)
    for matrix,val in ((d,r),(d2,r2),(do,ro)):
        check=pair_radial(matrix,B)
        if (check is None) != (val is None) or (check is not None and
                not check[0]-1e-7<=val<=check[1]+1e-7):
            raise ArithmeticError("LP radius disagrees with independent two-peer recursion")
    delta=abs(z-z2) if r is not None and r2 is not None else None
    pair=None
    if r is not None and r2 is not None and min(r,r2)>NUM:
        pair=2*a*e/(min(r,r2)+e)
        if delta>pair+1e-6:
            raise AssertionError("two-sided certificate violated")
    one=None
    if r is not None and r>e+NUM:
        one=2*a*e/r
        if delta is None or delta>one+1e-6:
            raise AssertionError("one-image certificate violated")
    return dict(r=r,r2=r2,ro=ro,delta=delta,z=z,z2=z2,
                pair=pair,one=one,phase=int(np.all((d.min(1)<=0)&(d.max(1)>=0))),
                rnk=rank(d), eps=e, disper=float(np.ptp(b,axis=1).max()))


def precommit(ep,j,peers):
    """Allocation only accesses training piece and prior decisions. Holding
    weights drift within evaluation block, not in benchmark identity budget."""
    n=len(peers)
    state={m:(np.full(n,1/n),.5) for m in MODES}
    records=[]
    for train,test,b,_,o in ep:
        d=b[peers]-b[j]
        predicted=21*(train[:,1:].mean(0)[peers]-train[:,1:].mean(0)[j])
        rec={}
        for mode in MODES:
            prev,B=state[mode]
            w=allocate(predicted,d,B,prev,mode)
            if w is None:
                rec[mode]=None
                continue
            used=.5*np.abs(w-prev).sum()
            if used>B+1e-7 or np.min(w)<-1e-8:
                raise ArithmeticError("benchmark violated its motion budget")
            if mode=="exact" and abs(d@w)>1e-8:
                raise ArithmeticError("hard rule violated loading match")
            if mode=="band" and abs(d@w)>.01+1e-8:
                raise ArithmeticError("band violated loading match")
            state[mode]=(w,max(0.,B-used))
            levels=np.cumprod(1+test[:,1:][:,peers],axis=0)@w
            path=np.r_[1.,levels]
            later=(path[1:]/path[:-1]-1).reshape(-1,1)
            realized=float(beta(np.column_stack([test[:,0],later]))[0]-o[j])
            rec[mode]=dict(gap_bp=float(1e4*(goal(test,j,peers)@w)),
                           lag_abs_beta=float(abs(d@w)),later_abs_beta=abs(realized),
                           allocated_motion=float(used))
        records.append(rec)
    return records


def stats(seq):
    a=np.array([x for x in seq if x is not None],dtype=float)
    if not len(a):
        return dict(n=0)
    return dict(n=len(a),avg=float(a.mean()),med=float(np.median(a)),
                q10=float(np.quantile(a,.1)),q90=float(np.quantile(a,.9)),
                min=float(a.min()),max=float(a.max()))


def summarize_stress(records):
    out={}
    for B, r in sorted(records.items()):
        out[str(B)] = dict(
            cases=len(r), datewise=int(sum(x["phase"] for x in r)),
            stacked=int(sum(x["r"] is not None for x in r)),
            interior=int(sum(x["r"] is not None and x["r"]>NUM for x in r)),
            split_stacked=int(sum(x["r2"] is not None for x in r)),
            realized_stacked=int(sum(x["ro"] is not None for x in r)),
            realized_interior=int(sum(x["ro"] is not None and x["ro"]>NUM for x in r)),
            supported_exposure_perturbations={
                str(e):int(sum(x["r"] is not None and x["r"]>e+NUM for x in r))
                for e in EPS},
            rank_counts={str(k):int(sum(x["rnk"]==k for x in r)) for k in range(4)},
            cert_positive_sign=int(sum(x["pair"] is not None and x["z"]>x["pair"]+NUM
                                       for x in r)),
            cert_negative_sign=int(sum(x["pair"] is not None and x["z"]<-x["pair"]-NUM
                                       for x in r)),
            same_sign=int(sum(x["z"] is not None and x["z2"] is not None and
                              np.sign(x["z"])==np.sign(x["z2"]) for x in r)),
            **{k:stats(x[k] for x in r) for k in ["r","r2","ro","delta","eps","pair","one","disper","z"]})
    return out


def summarize_pre(records):
    comparable=[entry for entry in records if all(entry[m] is not None for m in MODES)]
    compare_soft=[entry for entry in records if all(entry[m] is not None for m in
                                                     ("raw","equal","soft"))]
    def modes(entries, names):
        return {m: {key: stats(x[m][key] for x in entries if x[m] is not None)
                    for key in ("gap_bp","lag_abs_beta","later_abs_beta","allocated_motion")} for m in names}
    return dict(cases=len(records), paired_cases=len(comparable),
                coverage={m:sum(x[m] is not None for x in records) for m in MODES},
                all_valid=modes(records,MODES), paired=modes(comparable,MODES),
                always_available_comparisons=modes(compare_soft,("equal","raw","soft")))


def run(frame,funds):
    dates=frame.index
    daily=frame[["anchor",*funds]].pct_change(fill_method=None).iloc[1:]
    vals=daily.to_numpy()
    if len(vals)!=len(dates)-1 or not np.isfinite(vals).all():
        raise ValueError("nonfinite returns")
    exceed={c:int(sum(np.abs(daily[c])>.2)) for c in daily}
    summary={}
    data=defaultdict(lambda: {"geometry":defaultdict(list),"prospective":[],"dates":[]})
    byfund=defaultdict(lambda: {"geometry":defaultdict(list),"prospective":[],"dates":[]})
    for seg,start,stop,ep in epochs(vals,daily.index):
        d=data[seg]; d["dates"].append((start,stop))
        for j,name in enumerate(funds):
            sub=byfund[(seg,name)]
            peers=np.array([i for i in range(len(funds)) if i!=j])
            for B in MOTION:
                s=stress(ep,j,peers,B)
                d["geometry"][B].append(s); sub["geometry"][B].append(s)
            p=precommit(ep,j,peers)
            d["prospective"].extend(p); sub["prospective"].extend(p)
    if not data:
        raise ValueError("no evaluable episodes")
    for seg,d in data.items():
        summary[seg]=dict(episodes=len(d["dates"]),
            episode_min_start=d["dates"][0][0].date().isoformat(),
            episode_max_end=d["dates"][-1][1].date().isoformat(),
            geometry=summarize_stress(d["geometry"]),
            prospective=summarize_pre(d["prospective"]),
            within_fund_geometry={name:summarize_stress(byfund[(seg,name)]["geometry"])
                                  for name in funds})
    return dict(observed_levels=len(frame),
                first=dates[0].date().isoformat(),
                last=dates[-1].date().isoformat(),
                abnormal_abs_gt_20pct_count=exceed, segments=summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("group",choices=list(UNIVERSE))
    p.add_argument("--label",required=True,choices=["price-diagnostic","total-return","synthetic"])
    p.add_argument("--no-within-fund",action="store_true")
    args=p.parse_args()
    frame=pd.read_csv(args.panel,parse_dates=["date"],index_col="date")
    expected=["anchor",*UNIVERSE[args.group]]
    if (not frame.index.is_monotonic_increasing or not frame.index.is_unique or
        list(frame.columns)!=expected or frame.isna().any().any() or (frame<=0).any().any()):
        raise ValueError("expected sorted and unique dates, positive complete levels, locked panel order")
    if frame.index[0] > pd.Timestamp("2021-01-31"):
        raise ValueError("2021 archive missing")
    if frame.index[-1] < pd.Timestamp("2025-12-25"):
        raise ValueError("2025 year end missing")
    o=run(frame,UNIVERSE[args.group])
    if args.no_within_fund:
        for s in o["segments"].values():
            del s["within_fund_geometry"]
    print(json.dumps(dict(panel_sha256=sha256(args.panel.read_bytes()).hexdigest(),
                          group=args.group,label=args.label,**o),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
