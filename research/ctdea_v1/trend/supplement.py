"""Build the paper's static figure and navigation ledgers without raw prices."""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
DAY = '2026-12-16' # design vintage, not wall clock at replay
BASE = 'fc4e7da9a46458eb9803560357e80d8bfbcf8791'
VERSION = 'f54cb6f67991735299deabd74267d622853b132d'


def figure(rows):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 415" role="img" aria-labelledby="title desc">',
             '<title id="title">Two residual variance shares across horizons</title>',
             '<desc id="desc">Both increase through 21 sessions, then decline. At 252 sessions at most six windows are disjoint. Lines are descriptive only.</desc>',
             '<rect width="920" height="415" rx="10" fill="#f6f8fb"/>',
             '<g font-family="Inter, Arial, sans-serif" fill="#18293e">']
    def label(x,y,t,size=14,anchor='start',bold=False,color='#18293e'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{600 if bold else 400}">{t}</text>')
    label(26,35,'Nine A-share price indices  /  Variance outside one direction',23,bold=True)
    label(26,61,'Centered log changes · all available endpoints per horizon · 23 Jul 2020 to 17 Nov 2026',15)
    label(26,91,'Equal direction  Q',15,bold=True,color='#a04325')
    label(225,91,'Best direction  Ψ',15,bold=True,color='#056c71')
    label(887,91,'Lower = more concentrated',14,'end')
    x = [166+134*i for i in range(6)]
    for j in (0,5,10,15,20,25):
        y = 310-j*8
        label(116,y+5,f'{j}%',13,'end')
        lines.append(f'<path d="M130 {y}H880" stroke="#d3dbe4" />')
    for key,col,dy in [('q','#a04325',-12),('psi','#056c71',22)]:
        z = [float(a[key])*100 for a in rows]
        pts = ' '.join(f'{xi},{310-v*8:.2f}' for xi,v in zip(x,z))
        lines.append(f'<polyline points="{pts}" stroke="{col}" stroke-width="2.6" fill="none"/>')
        for xi,v in zip(x,z):
            y = 310-v*8
            lines.append(f'<circle cx="{xi}" cy="{y:.2f}" r="4.6" fill="{col}"/>')
            label(xi,round(y+dy),f'{v:.1f}%',14,'middle',True,col)
    label(26,340,'Sessions',14,bold=True)
    label(26,364,'Disjoint max.',14,bold=True)
    for xi,row in zip(x,rows):
        label(xi,340,row['h'],15,'middle',True)
        label(xi,364,row['disjoint_capacity'],14,'middle')
    label(26,397,'Horizons are categorical. Overlapping windows are dependent; these are not estimates of permanent rank.',14)
    return '\n'.join(lines+['</g></svg>',''])


def main(root):
    def read(name):
        with (root/(name+'.csv')).open(newline='',encoding='utf8') as f:
            return list(csv.DictReader(f))
    def write(name,header,items):
        with (root/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            wr = csv.writer(f,lineterminator='\n')
            wr.writerow(header.split(','))
            for values in items:
                assert len(values)==len(header.split(','))
                wr.writerow(values)
    (root/'scales.svg').write_text(figure([r for r in read('scales') if r['panel']=='nine']),encoding='utf8')
    specs,results = [],[]
    for r in read('bands'):
        sid = r['metric']+'_'+r['length']
        primary = 'yes' if r['length']=='63' else 'no'
        specs.append([sid,'shape','run','yes','concentration vs equal weights',r['metric'],
            '21 minus 1','nine on same endpoints','21 vs 1','calendar endpoints',
            'centered increments','shared days','joint circular block '+r['length'],
            'paired-2',primary,DAY,'exploratory; block alternatives sensitivity only'])
        results.append([sid,r['estimate'],'share change',r['se'],r['lo'],r['hi'],'',r['n'],9,
                        primary,'indeterminate',DAY,VERSION,BASE,'bands.csv; Monte Carlo limits apply'])
    # One row per secondary design family; the linked tables give every cell,
    # including all lag, horizon, panel, persistence and simulation settings.
    for key,why,measure in [
        ('paired','calendar and universe sensitivity','paired deltas'),
        ('scales','nonmonotonicity','variance shares, absolute dispersion'),
        ('loadings','unequal loading','unit-norm leading direction'),
        ('signed_flat_top','positivity failure','signed eigenvalues'),
        ('trace','VECM sensitivity','sequential rank'),
        ('spreads','equal loading stability','ADF and KPSS'),
        ('drop_one','concentration in a single index','paired deltas'),
        ('sign_reference','sign-symmetric benchmark','sign-flip quantiles'),
        ('identification','moment infeasibility','normalized necessary error floors'),
        ('q_attribution','denominator and edge effects','exact contribution'),
        ('simulation','calibration and counterexamples','joint coverage, directional hits')]:
        fn = key+'.csv'
        specs.append([key,'diagnostic','run','yes',why,measure,'see '+fn,'protocol and '+fn,
                      'all stated cells','as defined','see THEORY.md','see extension.json',
                      'descriptive','none','no',DAY,'simulation details fixed in code, not all in protocol'])
        results.append([key,'see '+fn,measure,'','','','','','','no','descriptive',DAY,VERSION,
                        'synthetic' if key=='simulation' else BASE,str(len(read(key)))+' rows retained'])
    write('specification_ledger','spec_id,family,status,defined_before_result,reason,outcome,event_or_exposure,sample_rule,horizon,weighting,model,controls_or_benchmarks,inference_method,multiplicity_family,primary,created_at,notes',specs)
    write('results_ledger','spec_id,estimate,effect_unit,se,ci_low,ci_high,p_value,n_obs,n_entities,primary,result_status,run_at,code_version,data_version,notes',results)
    claims = [
        ('M1','Paired monthly compression unsupported','bands.csv; paired.csv; sign_reference.csv','temporal dependence and power','indeterminate'),
        ('M2','Annual concentration has very few disjoint windows','scales.csv; ../../audit/crosscheck.json','phase sensitivity','descriptive only'),
        ('M3','No unique permanent rank warranted','trace.csv; spreads.csv; signed_flat_top.csv','model dependence','not a rank estimate'),
        ('M4','Point moments fail restricted AR mixture','identification.csv; ../THEORY.md','sampling noise unresolved','sample infeasibility only'),
        ('M5','Paired compression not diagnostic of unique rank','simulation.csv; ../THEORY.md','conditional model','counterexample, not prevalence'),
        ('M6','Endpoint and lag contributions add up','q_attribution.csv','not causal','arithmetic identity')]
    write('claim_evidence_matrix','claim_id,manuscript_claim,claim_level,evidence_type,evidence_pointer,verified,alternative_explanation_status,allowed_wording,notes',
          [[i,c,'D','computed',file,'yes',r,w,'pilot only'] for i,c,file,r,w in claims])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'results')
    main(parser.parse_args().out)
