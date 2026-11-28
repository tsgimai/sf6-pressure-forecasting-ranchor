from __future__ import annotations
import numpy as np
import torch
from . import pairs
M={"yflat":pairs.yflat}

def train_stats(pack):
    flat=pack["raw"].reshape(-1,2)
    return {"center":flat.mean(0).tolist(),"scale":np.maximum(flat.std(0),[1.,.001]).tolist()}
def standard(pack, stats):
    x = pack['x'].reshape(-1, 16, 2)
    return ((x - np.array(stats['center'])) / np.array(stats['scale'])).astype(np.float32)

A={"standard":standard}
def prepare(pack,stats):
    x=A['standard'](pack,stats).reshape(-1,2,16,2)
    c=np.broadcast_to(pack['x'][:1],pack['x'].shape).reshape(-1,16,2)
    clean=((c-np.array(stats['center']))/np.array(stats['scale'])).astype(np.float32).reshape(-1,2,16,2)
    y=M['yflat'](pack,stats)[:,2].astype(np.float32).reshape(-1,2)
    mask=(np.abs(x[:,:,:,0]-clean[:,:,:,0])>1e-6).astype(np.float32)
    ongoing=np.tile(pack['md']['phase']=='ongoing',len(pack['condition_ids']))
    return tuple(torch.from_numpy(z.copy()) for z in [x,clean,y,mask,ongoing])
