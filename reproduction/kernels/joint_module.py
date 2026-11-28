"""Explicit runtime adapter; pinned official source files remain unchanged."""
import types
import torch
from torch import nn
from torch.nn import functional as F

class Reliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Conv1d(2,16,3,padding=1,padding_mode='replicate')
        self.head=nn.Conv1d(16,1,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):
        r=.05+.95*torch.sigmoid(self.head(F.gelu(self.body(x.transpose(1,2)))))
        r=F.avg_pool1d(r,4,2).squeeze(1)
        log=r.log();return log-log[:,:1]

def biased_scores(attn,q,k,G):
    base=attn._original_scores(q,k,G)
    return base+attn._reliability_bias[:,None,None,:]

class ForecastSystem(nn.Module):
    def __init__(self,backbone,kind,repair_class):
        super().__init__();self.backbone=backbone;self.kind=kind
        self.repair=repair_class(gated=True) if kind.startswith('repair') else None
        self.reliability=Reliability() if kind=='reliability' else None
        if self.reliability is not None:
            for layer in self.backbone.model.backbone.encoder.layers:
                attn=layer.self_attn;attn._original_scores=attn.compute_mahalanobis_attention
                attn.compute_mahalanobis_attention=types.MethodType(biased_scores,attn)
        if kind=='repair_frozen':
            for p in self.backbone.parameters():p.requires_grad=False
    def train(self,mode=True):
        super().train(mode)
        if self.kind=='repair_frozen':self.backbone.eval()
        return self
    def forward(self,x):
        logits=None;z=x
        if self.repair is not None:z,logits=self.repair(x)
        if self.reliability is not None:
            bias=self.reliability(x)
            for layer in self.backbone.model.backbone.encoder.layers:layer.self_attn._reliability_bias=bias
        output,aux=self.backbone(z.reshape(-1,32,1))
        return output[:,0,0],aux.mean() if aux.numel() else output.new_zeros(()),z,logits
