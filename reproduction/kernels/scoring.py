from __future__ import annotations
import numpy as np
def independent_score(pred,pack):
    md=pack['md'];target=pack['y'][:,:,2]
    keep=(md['phase']=='ongoing') & ~np.char.startswith(md['case'],'nonlinear')
    groups={}
    for i in np.flatnonzero(keep):groups.setdefault((int(md['seed'][i]),str(md['case'][i]),int(md['scenario'][i])),[]).append(i)
    def avg(v):
        byseed={}
        for (seed,case,scenario),ix in groups.items():byseed.setdefault(seed,[]).append(float(v[ix].mean()))
        return float(np.mean([np.mean(byseed[s]) for s in sorted(byseed)]))
    err=np.abs(pred-target[None])
    response=np.abs((pred[:,:,1]-pred[:,:,0])-(target[:,1]-target[:,0])[None])
    result=dict(clean_mae=avg(err[0].mean(1)),dirty_mae=avg(err[1:].mean((0,2))),positive_increment=avg(np.maximum(err[1:]-err[:1],0).mean((0,2))),response_mae=avg(response[0]),normal_clean=avg(err[0,:,0]),normal_main=avg(err[1:,:,0].mean(0)),response_dirty=avg(response[1:].mean(0)))
    result['risk']=.5*(result['dirty_mae']+result['positive_increment'])
    return result

def primary_score(pred,pack):
    """Score clean and main 1/2-sample conditions; keep held-out 3-sample stress separate."""
    ids=pack['condition_ids']
    indices=[ids.index(v) for v in [0,1,2,4,5]]
    view=dict(pack,condition_ids=[0,1,2,4,5])
    return independent_score(pred[indices],view)
