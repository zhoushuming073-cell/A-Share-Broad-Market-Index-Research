"""V3 replay; only authorized local/download caches, no price output in Git."""
from argparse import ArgumentParser
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ENV=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
         MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')


def run(cwd,*args,cap=False):
    p=subprocess.run([sys.executable,'-B',*map(str,args)],cwd=cwd,check=True,text=True,env=ENV,
                     stdout=subprocess.PIPE if cap else None)
    return p.stdout


def equ(a,b):
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            raise AssertionError("Object keys differ")
        for k in a:
            equ(a[k],b[k])
    elif isinstance(a,list):
        if len(a)!=len(b):
            raise AssertionError("Lengths differ")
        for l,r in zip(a,b):
            equ(l,r)
    elif a!=b:
        try:
            if math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-9):
                return
        except (TypeError,ValueError):
            pass
        raise AssertionError(f"Values differ: {a!r}, {b!r}")


def csvrows(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=HERE.parents[1])
    p.add_argument('--v1-core',type=Path,default=HERE.parent/'ctdea_v1/trend')
    p.add_argument('--fetch',action='store_true')
    a=p.parse_args()
    cache=a.cache.resolve()
    run(HERE,'inputs.py','--cache',cache,'--repo',a.repo.resolve(),*(['--fetch'] if a.fetch else []))
    run(HERE/'dea','-m','unittest','discover','-v')
    with tempfile.TemporaryDirectory() as work:
        d=Path(work)
        run(HERE/'trend','external.py','--input',cache/'indices_price.csv',
            '--out',d/'index','--v1-core',a.v1_core.resolve())
        for name in ('scales','paired','v2_necessary_error'):
            equ(csvrows(d/'index'/f'{name}.csv'),csvrows(HERE/'trend/results'/f'{name}.csv'))
        run(HERE/'audit','external.py','--input',cache/'indices_price.csv',
            '--results',HERE/'trend/results',cap=True)
        run(HERE/'dea','assemble.py',cache/'funds_price.csv',d/'adjusted','--unit-normalized')
        for group in ('CSI300','CSI500'):
            for anchor in ('mandate','common'):
                key=f'{group}_{anchor}'
                fname=key+'_unit_normalized_aggregate.json'
                expected=json.loads((HERE/'dea'/fname).read_text(encoding='utf8'))
                args=[] if any('within_fund_geometry' in q for q in expected['segments'].values()) else ['--no-within-fund']
                s=run(HERE/'dea','study.py',d/'adjusted'/f'{key}.csv',group,
                      '--label','price-diagnostic',*args,cap=True)
                equ(expected,json.loads(s))
        run(HERE/'audit','fund_compare.py','--input',cache/'funds_price.csv',
                      '--results',HERE/'dea','--kind','unit_normalized',cap=True)
    print("Replay passed: pinned source hashes, synthetic tests, 48 U.S. index rows and all four corrected ETF study aggregates. Independent checks also passed.")


if __name__=='__main__':
    main()
