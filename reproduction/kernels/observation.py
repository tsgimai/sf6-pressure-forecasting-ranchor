from __future__ import annotations
import numpy as np
from . import pairs, events
M={'data':pairs.data}
B={'CASES':events.CASES,'COVERED':events.COVERED}
CONDS=events.CONDS
def schedule(seed,case_id):
    rng=np.random.default_rng(int(seed)+701000+100003*int(case_id))
    slots=np.arange(16,428,4)+int(rng.integers(0,4))
    starts=np.sort(rng.choice(slots,size=24,replace=False))
    signs=rng.choice([-1,1],size=24)
    return dict(starts=starts.tolist(),signs=signs.tolist(),rng_seed=int(seed)+701000+100003*int(case_id),independent_of_event_start=True)

def errors(sc):
    e=np.zeros((7,432))
    for i,(amp,d) in enumerate(CONDS):
        for at,sgn in zip(sc['starts'],sc['signs']):e[i,at:at+d]+=amp*sgn
    return e

def data(split):
    start={'TRAIN':9961001,'DEV':9971001,'TEST':11411001}[split];count=32 if split=='TEST' else 8
    cases=B['CASES'] if split=='TEST' else B['COVERED'];ids=list(range(7)) if split=='TEST' else [0,1,2,4,5]
    p=M['data'](range(start,start+count),cases,ids);lookup={}
    for ri,r in enumerate(p['record_meta']):
        sc=schedule(r['seed'],B['CASES'].index(r['case']));r['measurement_schedule']=sc
        lookup[r['seed'],r['case']]=(ri,errors(sc))
    for j in range(len(p['y'])):
        ri,e=lookup[int(p['md']['seed'][j]),str(p['md']['case'][j])];o=int(p['md']['origin'][j]);b=int(p['md']['scenario'][j])+1
        clean=p['raw'][ri,[0,b],o-15:o+1];p['x'][:,j]=clean[None]
        p['x'][:,j,:,:,0]+=e[ids,None,o-15:o+1]
    return p

def data_for(seeds,cases,ids,independent_spikes=True):
    p=pairs.data(seeds,cases,ids)
    if not independent_spikes:return p
    lookup={}
    for ri,r in enumerate(p["record_meta"]):
        sc=schedule(r["seed"],events.CASES.index(r["case"]))
        r["measurement_schedule"]=sc
        lookup[r["seed"],r["case"]]=(ri,errors(sc))
    for j in range(len(p["y"])):
        ri,e=lookup[int(p["md"]["seed"][j]),str(p["md"]["case"][j])]
        o=int(p["md"]["origin"][j]);b=int(p["md"]["scenario"][j])+1
        p["x"][:,j]=p["raw"][ri,[0,b],o-15:o+1][None]
        p["x"][:,j,:,:,0]+=e[ids,None,o-15:o+1]
    return p
