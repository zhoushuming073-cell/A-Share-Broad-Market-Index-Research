"""Frozen synthetic calibration. No market data and no fitted hyperparameters."""
import argparse
from pathlib import Path
import csv
import json
from recovery import cheb_width, modulus

CASES={'consecutive5':[1,2,3,4,5], 'market_horizons':[1,5,21,63,126,252]}
PERSIST=(.70,.95,.995)
ERRORS=(0.,.0001,.001,.01)
N=(1,2,3,5,10,21,63,252)


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'exact.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['R','N_returns','sharp_worst_case_permanent_mass_gap'])
        for R in PERSIST:
            for n in N:
                w.writerow([R,n,format(cheb_width(n,R),'.12g')])
    grid=[]
    witness={}
    for name,scales in CASES.items():
        for R in PERSIST:
            for e in ERRORS:
                r=modulus(scales,R,e)
                data={k:float(v) for k,v in r.items() if k not in ('a','positive','negative')}
                grid.append(dict(family=name,R=R,epsilon=e,**data))
                witness[f'{name}:{R}:{e}']=r
                print(name,R,e,data['grid_primal'],data['dual_upper'],flush=True)
    with (out/'noisy.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(grid[0]),lineterminator='\n')
        w.writeheader()
        w.writerows({k:format(v,'.12g') if isinstance(v,float) else v for k,v in r.items()} for r in grid)
    (out/'witnesses.json').write_text(json.dumps(witness,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path(__file__).parent/'results')
    run(p.parse_args().out)
