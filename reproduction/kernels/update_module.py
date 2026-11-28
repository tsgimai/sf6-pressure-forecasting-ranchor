"""Unchanged author ConFIG, plus explicit direction-only update projection."""
import importlib,sys,types
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
import torch
pkg=types.ModuleType('sf6_author_conflictfree');pkg.__path__=[str(Path(__file__).resolve().parent/'vendor/conflictfree')]
sys.modules['sf6_author_conflictfree']=pkg
author=importlib.import_module('sf6_author_conflictfree.grad_operator')
def config_direction(g):
    keep=g.norm(dim=1)>1e-12
    return author.ConFIG_update(g[keep]) if keep.any() else g.sum(0)*0
def cone_projection(g,u):
    a=np.asarray(g,dtype=np.float64);u=np.asarray(u,dtype=np.float64);norm=np.linalg.norm(a,axis=1);a=a[norm>1e-12]/norm[norm>1e-12,None]
    if not len(a):return u.copy()
    lam,_=nnls(a.T,-u,maxiter=200);p=u+a.T@lam
    assert np.min(a@p)>=-1e-10*np.linalg.norm(u)-1e-12
    return p
def cosine_margins(g,d):
    g=np.asarray(g,dtype=np.float64);d=np.asarray(d,dtype=np.float64);norm=np.linalg.norm(g,axis=1);active=norm>1e-12
    cosine=(g@d)/(norm*np.linalg.norm(d)+1e-30)
    return cosine,active
