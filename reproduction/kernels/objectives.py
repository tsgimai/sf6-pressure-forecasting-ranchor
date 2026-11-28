from __future__ import annotations
import numpy as np
import torch
from .update_module import config_direction
def flatgrad(loss,params,retain):
    gs=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g,p in zip(gs,params)]).detach()

def apply(params,g):
    at=0
    for p in params:p.grad=g[at:at+p.numel()].reshape_as(p).clone();at+=p.numel()
    assert at==len(g)
def penalties(p,targets,on):
    # [dirty/clean, paired sample, physical branch]
    p=p.reshape(2,-1,2);cons=(p[0]-p[1]).abs().mean()
    response=((p[:,:,1]-p[:,:,0])-(targets[:,1]-targets[:,0])[None]).abs()[:,on].mean() if on.any() else p.sum()*0
    return cons,response
J={'penalties':penalties}
def loss_replacement(output,target,ongoing,kind):
    if kind=='response': return J['penalties'](output.reshape(-1),target,ongoing)[1]
    if kind=='none': return None
    assert kind in ('E1','E2')
    if not ongoing.any(): return output.sum()*0
    ordinary=(output[:,ongoing]-target[ongoing][None]).abs().mean()
    return ordinary*(2. if kind=='E2' else 1.)

U={'loss_replacement':loss_replacement}
D={'flatgrad':flatgrad,'apply':apply}
P={'config_direction':config_direction}
def family_kind(family):return {'R':'response','E2':'E2'}[family]
def direction(model, obs, target, ongoing, reference, family, kappa):
    """The old U.step algebra, with only reference -> kappa * reference."""
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    model.train()
    pred, aux, _, _ = model(obs)
    errors = (pred.reshape(2, -1, 2) - target[None]).abs()
    values = [errors[:, :, 0].mean(), errors[:, :, 1].mean(), aux]
    weights = [.5, .5, 1.]
    model.eval()
    q = model(obs)[0].reshape(2, -1, 2)
    consistency, _ = J['penalties'](q.reshape(-1), target, ongoing)
    values.append(consistency)
    weights.append(.25)
    replacement = U['loss_replacement'](q, target, ongoing, family_kind(family))
    values.append(replacement)
    weights.append(.25)
    e = (q[:, :, 0] - target[:, 0][None]).abs()
    threshold = kappa * reference
    values.append(torch.relu(e - threshold).mean())
    weights.append(1.)
    grads = torch.stack([D['flatgrad'](value, params, i in (0, 1) or (i >= 3 and i < len(values) - 1))
                         for i, value in enumerate(values)])
    combined = P['config_direction'](grads * torch.tensor(weights)[:, None])
    assert torch.isfinite(combined).all()
    return params, combined, (e.detach() > threshold), grads

def step(model, opt, obs, target, ongoing, reference, family, kappa):
    params, combined, active, _ = direction(model, obs, target, ongoing, reference, family, kappa)
    opt.zero_grad()
    D['apply'](params, combined)
    opt.step()
    assert all(torch.isfinite(parameter).all() for parameter in params)
    return float(active.float().mean())
