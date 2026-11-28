"""Replay factorial arithmetic from extracted data/predictions; no training."""
from pathlib import Path
import argparse,csv,json
import numpy as np
GROUPS=('M00','M10','M01','M11');SEEDS=(79821,79822,79823)
METRICS=('normal','overall','response','I_plus')
STRATA=('covered_all','covered_continues','covered_stops','nonlinear','covered_three_sample')
CONTRASTS={'M10-M00':[-1,1,0,0],'M11-M01':[0,0,-1,1],'M01-M00':[-1,0,1,0],
           'M11-M10':[0,-1,0,1],'M11-M00':[-1,0,0,1],'interaction':[1,-1,-1,1]}

def replay(directory):
    directory=Path(directory)
    with np.load(directory/'F_DATA.npz') as z:
        target=z['y'][:,:,2];seed=z['seed'];case=z['case'];scenario=z['scenario'];phase=z['phase'];remaining=z['remaining']
    unique=sorted(set(seed));assert len(unique)==32
    stored=np.load(directory/'PER_SEED_METRICS.npz');v={};checks=0
    for g in GROUPS:
        for s in SEEDS:
            with np.load(directory/f'{g}_{s}.npz') as z:p=z['pred']
            error=p-target[None];ae=np.abs(error)
            for st in STRATA:
                mask=phase=='ongoing';nonlinear=np.char.startswith(case,'nonlinear')
                mask &= nonlinear if st=='nonlinear' else ~nonlinear
                if st=='covered_continues':mask &= remaining>=6
                if st=='covered_stops':mask &= remaining<6
                ix=[3,6] if st=='covered_three_sample' else [1,2,4,5]
                per_window=np.stack([ae[ix,:,0].mean(0),ae[ix].mean((0,2)),
                    np.abs(error[ix,:,1]-error[ix,:,0]).mean(0),np.maximum(ae[ix]-ae[[0]],0).mean((0,2))])
                out=[]
                for physical in unique:
                    chosen=np.flatnonzero(mask & (seed==physical))
                    pairs=sorted(set(zip(case[chosen],scenario[chosen])))
                    cell_indices=[chosen[(case[chosen]==c)&(scenario[chosen]==sc)] for c,sc in pairs]
                    out.append(np.mean([per_window[:,j].mean(1) for j in cell_indices],axis=0))
                arr=np.array(out).T
                for j,m in enumerate(METRICS):
                    v[g,s,st,m]=arr[j];np.testing.assert_allclose(arr[j],stored[f'{g}_{s}_{st}_{m}'],rtol=0,atol=1e-10);checks+=1
    draws=np.random.default_rng(1468926999).integers(0,32,(5000,32))
    table=list(csv.DictReader((directory/'CONTRASTS.csv').open(encoding='utf8')))
    for row in table:
        st,m,c=row['stratum'],row['metric'],row['contrast'];alpha=.025 if row['primary']=='True' else .05
        delta=sum(weight*np.mean([v[g,s,st,m] for s in SEEDS],axis=0) for g,weight in zip(GROUPS,CONTRASTS[c]))
        lo,hi=np.quantile(delta[draws].mean(1),[alpha/2,1-alpha/2])
        np.testing.assert_allclose([delta.mean(),lo,hi],[float(row[k]) for k in ('mean','low','high')],rtol=0,atol=1e-10);checks+=1
    report={'status':'FACTORIAL_NUMERICAL_REPLAY_PASS','checks':checks,'fixed_models':12,'physical_seeds':32,
            'scope':'saved-input/prediction metric and conditional interval replay; no retraining or field validation'}
    print(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);a=p.parse_args();replay(a.data)
