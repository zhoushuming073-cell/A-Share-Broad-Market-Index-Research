"""Replay index panel. Read only the nine vendor snapshots pinned by digest."""
import argparse
import hashlib
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from core import (H, METRICS, windows, cov, shape, paired, paired_cov,
                  difference, bands, identify)

HERE = Path(__file__).resolve().parent
CODES = ['399311','000903','000132','000300','000001','000985','000905','399006','000688']
SCALES = [1,5,21,63,126,252]
BASE = 'fc4e7da9a46458eb9803560357e80d8bfbcf8791'
HASHES = dict(zip(CODES, [
    'c737e2763cdf1d1e27d7bc329376fefead3b27e8574e6c2245528c01c41800ab',
    'd9541e56a4fe827924cdb577602ed756d064879c0d56f509c9b923f193cf8d14',
    '54419c9a4ee2ea7095b762919c4af664490068b061c41dc64f6c5d6114531d9e',
    '515374c6ceae12b3af1077fdae2c5cbb792a5e32ee5c4a8f9a9838445d32f5c6',
    '9061ff4534072cee51c37f85277c0be5bea774e5d0bbce37371e18953def5539',
    'ebf9510d1507451b128dc78b5919303acc2cf6e1965d13aac4be9329b4ed31aa',
    '224af13dd5b213381500f455daa84b103330eb853daac36ad5c4202dedcb08a4',
    'd6761b8bba2f0a500643d307d92fd605cfde89cbf31af0e2a360327fbcc04385',
    'f759cc3251a042187867e396bfce684f164241868cc908166a0a4906a8c0198f',
]))


def panels(repo):
    columns, lineage = {}, []
    for code in CODES:
        path, = (repo/'data/raw_index').glob(f'*_index_{code}_*.csv')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != HASHES[code]:
            raise ValueError(f'Snapshot mismatch: {path.name}, check committed bytes/line endings')
        s = pd.read_csv(path, encoding='utf-8-sig', usecols=['date','close'],
                        index_col='date', parse_dates=['date'])['close']
        if (not s.index.is_unique or not s.index.is_monotonic_increasing
                or not np.isfinite(s).all() or (s <= 0).any()
                or (s.index.weekday>4).any()):
            raise ValueError(f'Calendar or price problem: {code}')
        columns[code] = s
        lineage.append(dict(variable=code,source=str(path.relative_to(repo)),
            vendor_or_provider=path.name.split('_')[0],dataset_identifier=digest,
            economic_date=f'{s.index[0].date()}/{s.index[-1].date()}',
            release_time='day close; actual dissemination time unverified',
            available_time_used='historical snapshot in '+BASE,revision_vintage_policy='pinned bytes',
            point_in_time_verified='no',universe_selection_rule='fixed index in legacy set',
            survivorship_handling='retrospective index sample; no stock universe inference',
            identifier_mapping='provider + quoted code; see data/README.md',
            corporate_action_handling='provider price index; no reinvestment assumed',
            timezone_session='Asia/Shanghai close',missingness_handling='abort if gaps vs panel',
            notes='omit pre-launch data for 000688' if code=='000688' else 'full archive',
            rows=len(s),unchanged=int(s.diff().eq(0).sum()),minimum=s.min(),maximum=s.max()))
    px = pd.DataFrame(columns)
    nine = px.loc['2020-07-23':'2026-11-17', CODES]
    eight = px.loc['2015-01-05':'2026-11-17', CODES[:-1]]
    if (nine.shape != (1532,9) or eight.shape != (2884,8)
            or nine.isna().any().any() or eight.isna().any().any()):
        raise ValueError('Inconsistent calendars')
    return {'nine':nine,'pre2024':nine.loc[:'2023-12-31'],
            'from2024':nine.loc['2024-01-01':],'eight_long':eight,
            'pair_long':eight[['000300','000905']]}, lineage


def spectrum(c):
    lam, eig = np.linalg.eigh(c)
    v = eig[:,-1]
    v *= (1 if v.sum() >= 0 else -1)
    return lam[::-1],v


def scale_table(name, frame, r):
    scales,flat,loads = [],[],[]
    for h in SCALES:
        w = windows(r,h)
        c = cov(w)
        lam, v = spectrum(c)
        psi,q = shape(c)
        t = np.trace(c)
        scales.append(dict(panel=name,start=str(frame.index[0].date()),
            end=str(frame.index[-1].date()),p=len(c),h=h,n_windows=len(w),
            disjoint_capacity=len(r)//h,psi=psi,q=q,gap=q-psi,
            top_share=lam[0]/t,second_share=lam[1]/t,
            first_gap=(lam[0]-lam[1])/t,mean_variance=t/len(c),
            orthogonal_per_index=t*q/len(c),
            mean_pair_spread_variance=2*t*q/(len(c)-1),
            **{f'lambda{k+1}':a for k,a in enumerate(lam)}))
        loads.extend(dict(panel=name,h=h,code=code,loading=a)
                     for code,a in zip(frame.columns,v))
        if h <= 126:
            signed = 2*cov(windows(r,2*h))-c
            s = np.linalg.eigvalsh(signed)[::-1]
            flat.append(dict(panel=name,h=h,minimum=s[-1],
                             n_negative=int((s<0).sum()),
                             **{f'lambda{k+1}':a for k,a in enumerate(s)}))
    return scales,flat,loads


def decomposition(r):
    """Exact Q accounting: boundary/reweighting + cross-lag increments."""
    z = paired(r)
    c1,ch = paired_cov(z)
    q1,qh = shape(c1)[1],shape(ch)[1]
    offsets = np.stack([r[j:len(z)+j] for j in range(H)], axis=1)
    x = offsets-offsets.mean(0)
    white = x.reshape(-1,r.shape[1]).T @ x.reshape(-1,r.shape[1])/(H*len(z))
    pieces = [white-c1]
    for lag in range(1,H):
        a = x[:,:-lag].reshape(-1,r.shape[1])
        b = x[:,lag:].reshape(-1,r.shape[1])
        s = a.T@b/(H*len(z))
        pieces.append(s+s.T)
    np.testing.assert_allclose(sum(pieces),ch-c1,atol=1e-15)
    rows=[]
    for k,c in enumerate(pieces):
        total = np.trace(c)
        orth = total-c.sum()/len(c)
        rows.append(dict(term=('offset_edge' if k==0 else f'lag_{k}'),
                         total=total,orthogonal=orth,
                         contribution_q=(orth-q1*total)/np.trace(ch)))
    np.testing.assert_allclose(sum(a['contribution_q'] for a in rows),qh-q1,atol=1e-12)
    return rows


def formal(name,frame):
    """Descriptive diagnostics only: no data-driven lag or trend choice."""
    x = np.log(frame.to_numpy())
    trace, stationarity = [],[]
    for det in (-1,0,1):
        for k in (1,5,10):
            test = coint_johansen(x,det,k)
            cutoff = test.cvt[:,1]
            accept = np.where(test.lr1 <= cutoff)[0]
            rank = int(accept[0]) if len(accept) else x.shape[1]
            for i,(value,crit) in enumerate(zip(test.lr1,cutoff)):
                trace.append(dict(panel=name,det_order=det,lag_diff=k,
                                  null_rank_le=i,trace=value,critical95=crit,
                                  sequential_rank=rank,implied_trends=x.shape[1]-rank))
    for code in frame.columns:
        if code=='000300':
            continue
        y = np.log(frame[code].to_numpy()/frame['000300'].to_numpy())
        for trend in ('c','ct'):
            a = adfuller(y,maxlag=10,regression=trend,autolag=None)
            with warnings.catch_warnings(record=True) as warns:
                warnings.simplefilter('always')
                b = kpss(y,regression=trend,nlags=10)
            stationarity.append(dict(panel=name,vs_CSI300=code,trend=trend,lag=10,
                         adf=a[0],adf_p=a[1],adf_5=a[4]['5%'],
                         kpss=b[0],kpss_p_tabulated=b[1],kpss_5=b[3]['5%'],
                         kpss_p_censored=int(bool(warns)),
                         adf_reject_unit=int(a[0]<a[4]['5%']),
                         kpss_reject_stationary=int(b[0]>b[3]['5%'])))
    return trace,stationarity

def paired_tables(groups):
    c_list, blocks, drop, perm, bounds = [],[],[],[],[]
    rng = np.random.default_rng(121601)
    for key,x in groups.items():
        r = np.diff(np.log(x.to_numpy()),axis=0)
        z = paired(r)
        c = paired_cov(z)
        est = shape(c)
        for j,metric in enumerate(METRICS):
            c_list.append(dict(panel=key,metric=metric,n=len(z),daily=est[0,j],
                               monthly=est[1,j],delta=est[1,j]-est[0,j]))
        for R in (.7,.95,.995):
            bounds.append(dict(panel=key,**identify(*c,R)[0]))
        if key != 'nine':
            continue
        for length in (63,42,126):
            d,w,se = bands(z,rng,1999,length)
            for j,metric in enumerate(METRICS):
                blocks.append(dict(metric=metric,length=length,estimate=d[j],se=se[j],
                                   lo=d[j]-w,hi=d[j]+w,simult_radius=w,n=len(z),B=1999))
        for j,code in enumerate(x.columns):
            cc = paired_cov(np.delete(z,j,axis=2))
            dp,dq = difference(cc)
            drop.append(dict(omit=code,delta_psi=dp,delta_q=dq))
        random = np.random.default_rng(121602)
        rc = r-r.mean(0)
        draws = np.stack([difference(paired_cov(paired(
            rc*random.choice([-1,1],size=(len(r),1))))) for _ in range(999)])
        for j,m in enumerate(METRICS):
            q = np.quantile(draws[:,j],[.025,.5,.975])
            perm.append(dict(metric=m,observed=d[j],lo=q[0],median=q[1],hi=q[2],B=999))
        lag = decomposition(r)
    return {'paired':c_list,'bands':blocks,'drop_one':drop,'sign_reference':perm,
            'identification':bounds,'q_attribution':lag}


def run(repo,out):
    panels_, lineage = panels(repo)
    out.mkdir(parents=True,exist_ok=True)
    def write(name,rows):
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False,float_format='%.10g')
    write('data_provenance',lineage)
    tables = {k:[] for k in ('scales','signed_flat_top','loadings','trace','spreads')}
    for name,x in panels_.items():
        r = np.diff(np.log(x.to_numpy()),axis=0)
        ans = scale_table(name,x,r)+formal(name,x)
        for tab,rows in zip(tables,ans):
            tables[tab].extend(rows)
    tables.update(paired_tables(panels_))
    for tab,rows in tables.items():
        write(tab,rows)
    print(pd.DataFrame(tables['bands']).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=HERE.parents[2])
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args = parser.parse_args()
    run(args.repo,args.out)
