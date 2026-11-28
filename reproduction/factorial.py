"""Portable fixed-epoch continuation. Witness uses TRAIN only; run all needs six epochs."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import torch
from kernels import models,objectives
HERE=Path(__file__).resolve().parent
GROUPS={'M00':('E2',False),'M10':('R',False),'M01':('E2',True),'M11':('R',True)}

def save(path,obj):Path(path).write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def direction(model,obs,y,on,ref,family,consistency):
    params,g,active,grads=objectives.direction(model,obs,y,on,ref,family,.25)
    if not consistency:g=objectives.P['config_direction'](grads*torch.tensor([.5,.5,1.,0.,.25,1.])[:,None])
    return params,g

def train(seed,group,output,witness=False):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    inputs=HERE/'factorial_inputs';manifest=json.loads((inputs/'MANIFEST.json').read_text())
    for rel,h in manifest['files'].items():assert digest(inputs/rel)==h,rel
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    with np.load(inputs/'TRAIN.npz') as z:x,clean,y,on=[torch.from_numpy(z[k].copy()) for k in ('x','clean','y','ongoing')]
    ref=torch.from_numpy(np.load(inputs/f'REFERENCE_{seed}.npy'))
    model=models.make(seed);model.load_state_dict(torch.load(inputs/f'INITIAL_{seed}.pt',weights_only=True,map_location='cpu'))
    torch.manual_seed(seed+20000);rng=torch.Generator().manual_seed(seed+20001)
    opt=torch.optim.Adam(model.parameters(),lr=.0003);family,c=GROUPS[group];rows=[]
    for epoch in range(1,(1 if witness else 6)+1):
        start=time.monotonic();order=torch.randperm(len(x),generator=rng)
        stop=256 if witness else len(x)//128*128
        for at in range(0,stop,128):
            ix=order[at:at+128];obs=torch.cat([x[ix].reshape(-1,16,2),clean[ix].reshape(-1,16,2)])
            params,g=direction(model,obs,y[ix],on[ix],ref,family,c)
            opt.zero_grad();objectives.apply(params,g);opt.step()
        rows.append({'epoch':epoch,'updates':stop//128,'seconds':time.monotonic()-start})
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'order_rng':rng.get_state()},output/'STATE.pt')
    save(output/'COMPLETE.json',{'seed':seed,'group':group,'kappa':.25,'witness_only':witness,'epochs':rows,'source_sha256':digest(__file__),'test_used':False})
    print('TWO_UPDATE_WITNESS_COMPLETE' if witness else 'FIXED6_CONTINUATION_COMPLETE')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True,choices=[79821,79822,79823]);p.add_argument('--group',required=True,choices=list(GROUPS));p.add_argument('--output',required=True);p.add_argument('--witness',action='store_true')
    a=p.parse_args();train(a.seed,a.group,a.output,a.witness)
