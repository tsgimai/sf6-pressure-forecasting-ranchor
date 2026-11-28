from __future__ import annotations
import numpy as np
import torch,sys,importlib.util
from pathlib import Path
from types import SimpleNamespace
from .joint_module import ForecastSystem
from .inputs import standard

VENDOR=Path(__file__).resolve().parent.parent/"vendor/lga"
sys.path.insert(0,str(VENDOR))
spec=importlib.util.spec_from_file_location("sf6_portable_author_lga",VENDOR/"models/PatchTST.py")
AUTHOR=importlib.util.module_from_spec(spec);spec.loader.exec_module(AUTHOR)
INIT=79821
def config(lga):
    return SimpleNamespace(enc_in=1,seq_len=32,pred_len=1,e_layers=2,n_heads=4,d_model=32,d_ff=64,
        dropout=.1,fc_dropout=0.,patch_len=8,stride=4,padding_patch=None,revin=False,affine=False,
        subtract_last=False,eps=.01,d_G=16,lga=lga)

def make_model(name):
    torch.manual_seed(INIT)
    if name=='lstm_matched':return A['make_model'](INIT)
    model=AUTHOR.Model(config(name=='lga'))
    if name=='lga':
        torch.manual_seed(INIT);reference=AUTHOR.Model(config(False));state=model.state_dict();ref=reference.state_dict()
        for k in state:
            if k in ref and state[k].shape==ref[k].shape:state[k]=ref[k].clone()
        model.load_state_dict(state)
    return model

def forward(model,name,x):
    if name=='lstm_matched':return A['forward'](model,x),torch.zeros((),dtype=x.dtype)
    output,aux=model(x.reshape(-1,32,1))
    return output[:,0,0],aux.mean() if aux.numel() else torch.zeros((),dtype=x.dtype)

def fresh_backbone(seed):
    global INIT
    INIT=int(seed)
    return make_model("lga")

def make(seed,backbone_state=None):
    backbone=fresh_backbone(seed)
    if backbone_state is not None:backbone.load_state_dict(backbone_state)
    torch.manual_seed(seed+1000)
    return ForecastSystem(backbone,"continued",None)

def predict_flat(model,x,batch=1024):
    model.eval();out=[]
    with torch.no_grad():
        for j in range(0,len(x),batch):out.append(model(x[j:j+batch])[0].numpy().copy())
    return np.concatenate(out)

def predict(model,pack,stats):
    x=torch.from_numpy(standard(pack,stats))
    p=predict_flat(model,x).astype(np.float64)*stats["scale"][0]+stats["center"][0]
    return p.reshape(len(pack["condition_ids"]),len(pack["y"]),2)
