"""Finite-record stress experiment; no market calibration beyond dimensions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lfilter
from core import paired, difference, bands, g, H

N, P, REPS, INNER, SEED = 1531, 9, 300, 399, 121603
CASES = ('independent','overlap','high_corr','one_equal','one_unequal',
         'weak_addition','near_unit','break','scale_cluster')


def simulate(case, rng):
    """Returns, population changes (None for break), permanent rank."""
    z = rng.standard_normal
    i = np.eye(P)
    if case == 'independent':
        return z((N, P)), np.zeros(2), P
    if case == 'overlap':
        # Each synthetic index holds the same eight and a distinct ninth
        # independent stock shock. Linear innovations, not a buy-and-hold NAV.
        s = z((N, 8+P))
        return (s[:, :8].sum(1,keepdims=True)+s[:, 8:])/9, np.zeros(2), P
    f = z((N, 1))
    b = np.linspace(.5, 1.5, P)
    if case == 'break':
        w = np.where((np.arange(N) < N//2)[:, None], b, b[::-1])
        return w*f + .15*z((N,P)), None, None
    if case in ('high_corr','scale_cluster'):
        row = f + .15*z((N,P))
        if case == 'scale_cluster':
            # Stationary log-scale AR(1), independent of current innovations.
            y = lfilter([1.], [1., -.95],
                        np.r_[z(), np.sqrt(1-.95**2)*z(N-1)])
            row *= np.exp(.65*y)[:,None]
        return row, np.zeros(2), P
    if case != 'one_unequal':
        b = np.ones(P)
    sigma = .08 if case == 'weak_addition' else 0.
    phi = .999 if case == 'near_unit' else .70
    v = .45  # Var(Delta u), held constant as phi varies
    u0 = z((1,P)) * np.sqrt(v/(2*(1-phi)))
    innov = z((N,P)) * np.sqrt((1+phi)*v/2)
    u = lfilter([1.], [1., -phi], np.vstack([u0, innov]), axis=0)
    daily = b*f + sigma*z((N,P)) + np.diff(u,axis=0)
    B = np.outer(b,b) + sigma**2*i
    c = np.array([B + v*i, B + v*g(phi,H)*i])
    return daily, difference(c), (P if sigma else 1)


def run(out):
    rows = []
    for case, seed in zip(CASES,np.random.SeedSequence(SEED).spawn(len(CASES))):
        rg, rb = map(np.random.default_rng,seed.spawn(2))
        estimates, widths = [], []
        for _ in range(REPS):
            r, target, rank = simulate(case,rg)
            d,w,_ = bands(paired(r),rb,INNER,63)
            estimates.append(d)
            widths.append(w)
        x, w = np.array(estimates),np.array(widths)
        hit = np.all(x + w[:,None] < 0,axis=1)
        row = dict(case=case,n_paths=REPS,n_days=N,inner=INNER,rank=rank,
                   psi_mean=x[:,0].mean(),q_mean=x[:,1].mean(),
                   mean_radius=w.mean(),both_negative=hit.mean(),
                   both_negative_mcse=hit.std(ddof=1)/np.sqrt(REPS))
        if target is not None:
            cover = (np.abs(x-target).max(1) <= w)
            row.update(psi_true=target[0],q_true=target[1],
                       psi_bias=np.mean(x[:,0]-target[0]),
                       q_bias=np.mean(x[:,1]-target[1]),
                       coverage=cover.mean(),
                       coverage_mcse=cover.std(ddof=1)/np.sqrt(REPS))
        rows.append(row)
        print(case, row.get('coverage'), row['both_negative'], flush=True)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'simulation.csv',index=False,float_format='%.10g')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    run(parser.parse_args().out)
