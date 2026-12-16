"""Compare aggregate tables to clean-room two-peer and frozen decision replication."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from check import panel, sanity

TH=1e-8
MODES={'equal':'equal','raw':'unmatched','exact':'exact','band':'band','soft':'soft'}

def stats(r):
    a=np.asarray([x for x in r if x is not None],dtype=float)
    if not len(a):
        return {"n":0}
    return {"n":len(a),"avg":float(a.mean()),"med":float(np.median(a)),
            "q10":float(np.quantile(a,.1)),"q90":float(np.quantile(a,.9)),
            "min":float(a.min()),"max":float(a.max())}

def compare(path,ref,kind):
    count_geom=0; count_fore=0
    errs={}
    def chk(actual,ind,key):
        nonlocal count_geom,count_fore
        if isinstance(actual,dict):
            assert actual.keys()==ind.keys(),(key,actual.keys(),ind.keys())
            for k in actual:
                chk(actual[k],ind[k],key+'.'+k)
            return
        error=abs(actual-ind)
        if key.startswith("geom."):
            count_geom+=1
        else:
            count_fore+=1
        k=key.split('.')[-1]
        errs[k]=max(error,errs.get(k,0.))
        assert error<2e-6 or error<2e-8*(1+abs(actual)),(key,actual,ind,error)
    core={}
    for proxy in ('mandate','common'):
        fixed=kind=='unit_normalized'
        info,diag,fwd=panel(path,proxy,fixed)
        core[proxy]=dict()
        for grp in ('CSI300','CSI500'):
            cand=ref/f'{grp}_{proxy}_{kind}_aggregate.json'
            aggregate=json.loads(cand.read_text())
            for sg,S in [('early','diagnostic_2022_23'),('late','holdout_2024_25')]:
                orig=aggregate['segments'][S]
                geo=orig['geometry']
                kd=grp+'/'+sg
                p=info['same_mandate_aggregates'][kd]
                a=[row for row in fwd if row['group']==grp and row['label']==sg]
                mp=defaultdict(dict)
                for row in a:
                    mp[(row['first'],row['ticker'])][row['mode']]=row
                chk(orig['prospective']['cases'],len(mp),'forward.cases')
                core[proxy][kd]={'geometry':{},'prospective':{}}
                for B in ['0.0','0.5','2.0']:
                    g=geo[B]
                    d=[row for row in diag if row['group']==grp and row['label']==sg and row['B']==float(B)]
                    i=p[B]
                    for k,l in {'cases':'episodes','datewise':'all_dates_hull','stacked':'exact_feasible','interior':'positive_radius'}.items():
                        chk(g[k],i[l],'geom.'+k)
                    for k,l in [('r','r'),('r2','r63'),('eps','perturbation'),('z','score'),('ro','r_real')]:
                        chk(g[k],stats(x[l] for x in d),'geom.'+k)
                    if 'one' in g:
                        chk(g['one']['n'],i['radius_gt_perturbation'],'geom.one_case_count')
                    chk(g['delta'],stats(abs(x['score']-x['score63']) for x in d
                                         if x['score'] is not None and x['score63'] is not None),'geom.score_window_change')
                    core[proxy][kd]['geometry'][B]={k:g[k] for k in ['cases','stacked','interior']}
                    core[proxy][kd]['geometry'][B]['both_windows_feasible']=i['both_feasible']
                    core[proxy][kd]['geometry'][B]['one_sided_cases']=i['radius_gt_perturbation']
                v=orig['prospective']
                everywhere=[n for n in mp.values() if all(n[m]['weight'] is not None for m in MODES.values())]
                chk(v['paired_cases'],len(everywhere),'forward.paired_cases')
                for mode,m in MODES.items():
                    actual=[q[m] for q in mp.values() if q[m]['weight'] is not None]
                    chk(v['coverage'][mode],len(actual),'forward.coverage')
                    metrics= {'gap_bp':lambda q:1e4*q['gap'],
                               'lag_abs_beta':lambda q:abs(q['lag_beta_gap']),
                               'later_abs_beta':lambda q:abs(q['beta_gap']),
                               'allocated_motion':lambda q:q['motion']}
                    for k,fun in metrics.items():
                        chk(v['all_valid'][mode][k],stats(fun(q) for q in actual),'forward.'+k)
                        chk(v['paired'][mode][k],stats(fun(q[m]) for q in everywhere),'forward.paired.'+k)
                    core[proxy][kd]['prospective'][mode]={'coverage':len(actual),
                        'paired':len(everywhere),
                        'later_abs_beta_med':v['paired'][mode]['later_abs_beta'].get('med')}
    return {**sanity(),"raw_source_sha256":info["SHA256"],"comparison_geometry":count_geom,
            "comparison_prospective":count_fore,"max_numeric_disagreement":max(errs.values()),"results":core}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--kind',choices=('raw_contamination','unit_normalized'),default='unit_normalized')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    x=json.dumps(compare(a.input,a.results,a.kind),indent=2)+'\n'
    if a.out:
        a.out.write_text(x)
    print(x,end='')

if __name__=='__main__':
    main()

