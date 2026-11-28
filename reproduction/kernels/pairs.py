from __future__ import annotations
import numpy as np
import json
from . import events
V={n:getattr(events,n) for n in ['record','SCENARIOS','offsets','phase','errors']}
H=events.H
B={'CASES':events.CASES}
def data(seeds,cases,condition_ids):
    xs=[];ys=[];rows=[];raws=[];ms=[];qs=[];rm=[]
    for seed in seeds:
        for case in cases:
            case_id=B["CASES"].index(case)
            raw,mass,q,sc=V["record"](seed,case)
            hist=[];target=[];md=[]
            for si,(d,total) in enumerate(V["SCENARIOS"]):
                for offset in V["offsets"](d):
                    origin=sc["start"]+offset
                    hist.append(raw[[0,si+1],origin-15:origin+1])
                    target.append(raw[[0,si+1]][:,origin+H,0])
                    md.append(dict(seed=int(seed),case=case,case_id=case_id,scenario=si,duration=d,
                                   total=total,start=sc["start"],offset=offset,origin=origin,
                                   phase=V["phase"](offset,d),remaining=d-offset))
            x0=np.stack(hist)
            x=np.repeat(x0[None],len(condition_ids),axis=0)
            e=V["errors"](sc)[list(condition_ids)]
            for i,m in enumerate(md):
                o=m["origin"];x[:,i,:,:,0]+=e[:,None,o-15:o+1]
            np.testing.assert_array_equal(x[...,1],np.broadcast_to(x0[None,...,1],x[...,1].shape))
            xs.append(x);ys.append(np.stack(target));rows+=md
            raws.append(raw);ms.append(mass);qs.append(q)
            rm.append(dict(seed=int(seed),case=case,schedule=sc))
        print(json.dumps(dict(stage="data_seed",seed=int(seed))),flush=True)
    md={k:np.array([a[k] for a in rows]) for k in rows[0]}
    return dict(x=np.concatenate(xs,axis=1),y=np.concatenate(ys),md=md,raw=np.stack(raws),
                mass=np.stack(ms),q=np.stack(qs),record_meta=rm,condition_ids=list(condition_ids))

def yflat(pack,stats):
    y=np.broadcast_to(pack["y"][None],(len(pack["condition_ids"]),)+pack["y"].shape).reshape(-1,3)
    return (y-stats["center"][0])/stats["scale"][0]
