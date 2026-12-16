"""Recompute V2 in temporary files; only private read/write under temp dirs."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.environ.update({k:env[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})


def run(folder,*args,output=False):
    p=subprocess.run([sys.executable,'-B',*map(str,args)],cwd=HERE/folder,env=env,
                     text=True,check=True,capture_output=output)
    return p.stdout


def json_eq(expected,observed):
    if isinstance(expected,dict):
        assert expected.keys()==observed.keys()
        for k in expected:
            json_eq(expected[k],observed[k])
    elif isinstance(expected,list):
        assert len(expected)==len(observed)
        for a,b in zip(expected,observed):
            json_eq(a,b)
    elif isinstance(expected,float):
        assert math.isclose(expected,observed,rel_tol=1e-9,abs_tol=8e-13)
    else:
        assert expected==observed


def csv_rows(p):
    with p.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))


def main():
    run('trend','-m','unittest','discover','-v')
    run('dea','-m','unittest','discover','-v')
    with TemporaryDirectory() as d:
        temp=Path(d)
        run('trend','experiment.py','--out',temp)
        base=HERE/'trend/results'
        assert csv_rows(base/'exact.csv')==csv_rows(temp/'exact.csv')
        a,b=[csv_rows(p/'noisy.csv') for p in (base,temp)]
        assert len(a)==len(b)==24
        for x,y in zip(a,b):
            assert all(x[k]==y[k] for k in ('family','R','epsilon'))
            assert abs(float(x['grid_primal'])-float(y['grid_primal']))<3e-7
            assert -1e-7 <= float(y['gap']) < .002
            assert float(y['max_mass_error']) < 1e-8
            assert float(y['max_mismatch']) <= 2*float(x['epsilon'])+1e-8
        q=json.loads((temp/'witnesses.json').read_text())
        assert q.keys()==json.loads((base/'witnesses.json').read_text()).keys()
    dea=json.loads(run('dea','demo.py',output=True))
    json_eq(json.loads((HERE/'dea/demo.json').read_text()),dea)
    audit=json.loads(run('audit','independent.py',output=True))
    json_eq(json.loads((HERE/'audit/numerical_audit.json').read_text()),audit)
    print('Reproduced 24 exact widths, 24 grid bounds, 7 dynamic examples, 4 stability scores, and independent cross-checks.')


if __name__=='__main__':
    main()
