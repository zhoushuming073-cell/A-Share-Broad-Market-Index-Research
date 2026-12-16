"""Regenerate the research package in a temporary directory and compare.

Offline by default. Pass --pdf-dir DIR to also parse the six reports, adding
--fetch only when absent copies should be retrieved from the pinned SSE/issuer URLs.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')


def run(folder, *args, capture=False):
    proc = subprocess.run([sys.executable,'-B',*map(str,args)], cwd=HERE/folder,
                          env=ENV, check=True, text=True,
                          stdout=subprocess.PIPE if capture else None)
    if capture:
        return json.loads(proc.stdout)


def check(a,b,label):
    if type(a) is not type(b):
        raise AssertionError(f'Type mismatch at {label}')
    if isinstance(a,dict):
        if a.keys() != b.keys():
            raise AssertionError(f'Keys differ at {label}')
        for k in a:
            check(a[k],b[k],f'{label}/{k}')
    elif isinstance(a,list):
        if len(a) != len(b):
            raise AssertionError(f'Size mismatch at {label}')
        for i,(x,y) in enumerate(zip(a,b)):
            check(x,y,f'{label}/{i}')
    elif a!=b:
        try:
            if math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=2e-7):
                return
        except (ValueError,TypeError):
            pass
        raise AssertionError(f'Difference at {label}: {a!r} vs {b!r}')


def csv_rows(file):
    with file.open(newline='',encoding='utf8') as f:
        return list(csv.reader(f))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=HERE.parents[1])
    parser.add_argument('--pdf-dir',type=Path)
    parser.add_argument('--fetch',action='store_true')
    args=parser.parse_args()
    if args.fetch and not args.pdf_dir:
        parser.error('--fetch requires an external --pdf-dir')
    repo = args.repo.resolve()
    for folder in ('trend','dea'):
        run(folder,'-m','unittest','discover','-v')
    with TemporaryDirectory() as d:
        dest = Path(d).resolve()
        run('trend','empirical.py','--repo',repo,'--out',dest)
        run('trend','simulation.py','--out',dest)
        run('trend','supplement.py','--out',dest)
        ref = HERE/'trend/results'
        observed = sorted(p.name for p in dest.iterdir())
        if observed != sorted(p.name for p in ref.iterdir() if p.suffix in {'.svg','.csv'}):
            raise AssertionError('Result manifest mismatch')
        identical = 0
        for name in observed:
            if (dest/name).read_bytes()==(ref/name).read_bytes():
                identical+=1
                continue
            if name.endswith('.csv'):
                check(csv_rows(ref/name),csv_rows(dest/name),name)
            else:
                check((ref/name).read_text(),(dest/name).read_text(),name)
        print(f'Trend outputs: {len(observed)} passed, {identical} byte-identical.')
    audit = run('audit','check.py',repo,capture=True)
    check(json.loads((HERE/'audit/crosscheck.json').read_text()),audit,'independent')
    expected = json.loads((HERE/'dea/study.json').read_text())
    for r in expected['margins_bp_and_minimum_switching']:
        a = audit['exact_match_vertex_check_bp_B0_B05_B2'][r['code']]
        b = [float(r[k]) for k in ('fixed','primary','free')]
        check(a,b,r['code'])
    print('Independent archive, SVD, phase, perturbation and ETF vertex checks passed.')
    if args.pdf_dir:
        out = run('dea','study.py','--repo',repo,'--pdf-dir',args.pdf_dir.resolve(),
                  *(['--fetch'] if args.fetch else []),capture=True)
        check(expected,out,'funds')
        run('audit','check_paths.py','--repo',repo,'--pdf-dir',args.pdf_dir.resolve())
        print('Six PDFs, lagged exposures, all peer-path margins and LP diagnostics passed.')
    else:
        print('SKIPPED: source-PDF extraction and full ETF study. Use --pdf-dir to enable.')


if __name__ == '__main__':
    main()
