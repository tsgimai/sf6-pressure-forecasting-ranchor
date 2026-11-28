"""Portable synthetic pipeline. Smoke results are implementation checks only."""
from pathlib import Path
import os, sys
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import argparse, copy, hashlib, json, platform, time
import numpy as np
import scipy
import torch
from kernels import events, observation, pairs, inputs, models, objectives, scoring, selection

def save(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def batches(n,size,rng,max_batches):
    order=torch.randperm(n,generator=rng)
    stop=n//size*size
    if max_batches:stop=min(stop,max_batches*size)
    if stop<size:raise ValueError('Batch too small for the native LGA auxiliary; keep at least 256 histories.')
    return [order[p:p+size] for p in range(0,stop,size)]

def pretrain(pack,dev,stats,seed,cfg,folder):
    model=models.fresh_backbone(seed)
    torch.manual_seed(seed+100)
    rng=torch.Generator().manual_seed(seed+1000)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    x=torch.from_numpy(inputs.standard(pack,stats))
    y=torch.from_numpy(pairs.yflat(pack,stats)[:,2].astype(np.float32))
    dx=torch.from_numpy(inputs.standard(dev,stats))
    dy=pairs.yflat(dev,stats)[:,2].astype(np.float32)
    rows=[];best=None;state=None
    for epoch in range(1,cfg['pretrain_epochs']+1):
        model.train()
        order=batches(len(x),256,rng,cfg['max_batches_per_epoch'])
        for ix in order:
            opt.zero_grad();p,aux=models.forward(model,'lga',x[ix])
            loss=(p-y[ix]).abs().mean()+aux
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite pretraining loss')
            loss.backward();opt.step()
        model.eval();pred=[]
        with torch.no_grad():
            for i in range(0,len(dx),1024):pred.append(models.forward(model,'lga',dx[i:i+1024])[0].numpy().copy())
        score=float(np.abs(np.concatenate(pred)-dy).mean())
        rows.append(dict(epoch=epoch,dev_mae_pa=score*stats['scale'][0],updates=len(order)))
        if best is None or score<best:best=score;state=copy.deepcopy(model.state_dict());chosen=epoch
    torch.save(state,folder/'BACKBONE.pt')
    save(folder/'PRETRAIN_LOG.json',rows)
    return state,chosen

def reference(tx,dev,stats,seed,backbone,cfg,folder):
    model=models.make(seed,backbone);torch.manual_seed(seed+20000)
    rng=torch.Generator().manual_seed(seed+20001)
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    x,clean,y,_,on=inputs.prepare(tx,stats)
    rows=[];best=None;state=None
    for epoch in range(cfg['reference_epochs']+1):
        count=0
        if epoch:
            for ix in batches(len(x),128,rng,cfg['max_batches_per_epoch']):
                obs=torch.cat([x[ix].reshape(-1,16,2),clean[ix].reshape(-1,16,2)])
                target=torch.cat([y[ix].reshape(-1)]*2)
                model.train();p,aux,_,_=model(obs);loss=(p-target).abs().mean()+aux
                model.eval();objectives.penalties(model(obs)[0],y[ix],on[ix])
                opt.zero_grad();loss.backward();opt.step();count+=1
        pred=models.predict(model,dev,stats);score=scoring.primary_score(pred,dev)
        rows.append(dict(epoch=epoch,updates=count,**score))
        if best is None or score['risk']<best:
            best=score['risk'];state=copy.deepcopy(model.state_dict());chosen=epoch;ref_score=score
    model.load_state_dict(state);model.eval()
    hist=torch.cat([x[:,0],clean[:,0]])
    with torch.no_grad():
        p=torch.cat([model(hist[i:i+1024])[0].clone() for i in range(0,len(hist),1024)]).reshape(2,len(x))
    errors=(p-y[:,0][None]).abs()
    thresholds=errors.mean(1,keepdim=True)
    torch.save(state,folder/'REFERENCE.pt')
    np.savez_compressed(folder/'REFERENCE_NORMAL_TRAIN.npz',error=errors.numpy(),threshold=thresholds.numpy())
    save(folder/'REFERENCE_LOG.json',rows)
    return thresholds,chosen,ref_score

def train_cell(tx,dev,stats,seed,backbone,threshold,family,kappa,cfg,folder):
    folder.mkdir(parents=True,exist_ok=False)
    model=models.make(seed,backbone);torch.manual_seed(seed+20000)
    rng=torch.Generator().manual_seed(seed+20001)
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    x,clean,y,_,on=inputs.prepare(tx,stats)
    rows=[]
    for epoch in range(cfg['continuation_epochs']+1):
        steps=0
        if epoch:
            for ix in batches(len(x),128,rng,cfg['max_batches_per_epoch']):
                obs=torch.cat([x[ix].reshape(-1,16,2),clean[ix].reshape(-1,16,2)])
                objectives.step(model,opt,obs,y[ix],on[ix],threshold,family,kappa);steps+=1
        pred=models.predict(model,dev,stats);score=scoring.primary_score(pred,dev)
        rows.append(dict(epoch=epoch,updates=steps,**score))
    checkpoint=folder/'FIXED_EPOCH.pt';torch.save(model.state_dict(),checkpoint)
    np.savez_compressed(folder/'DEV_PREDICTIONS.npz',pred=pred)
    save(folder/'TRAIN_DEV_LOG.json',rows)
    check=models.make(seed,backbone);check.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
    np.testing.assert_array_equal(models.predict(check,dev,stats),pred)
    return dict(seed=seed,family=family,kappa=kappa,checkpoint=str(checkpoint.resolve()),checkpoint_sha256=digest(checkpoint),scores=score)

def group_cells(cells,cfg):
    groups=[]
    for family in ['R','E2']:
        for ki,kappa in enumerate(cfg['kappa_grid']):
            members=[c for c in cells if c['family']==family and c['kappa']==kappa]
            assert len(members)==len(cfg['initialization_seeds'])
            mean={key:float(np.mean([m['scores'][key] for m in members])) for key in members[0]['scores']}
            groups.append(dict(family=family,kappa=kappa,kappa_index=ki,epoch=cfg['continuation_epochs'],
                normal_main=mean['normal_main'],response_main=mean['response_dirty'],overall_main=mean['dirty_mae'],
                positive_increment_main=mean['positive_increment'],members=members))
    return groups

def per_seed_metrics(pred,pack,continues=False):
    md=pack['md'];target=pack['y'][:,:,2]
    keep=(md['phase']=='ongoing') & ~np.char.startswith(md['case'],'nonlinear')
    if continues:keep &= md['remaining']>=6
    ids=pack['condition_ids']
    main=[ids.index(v) for v in [1,2,4,5]]
    e=pred[[ids.index(0)]+main]-target[None]
    common=(e[:,:,0]+e[:,:,1])/2;diff=(e[:,:,1]-e[:,:,0])/2
    values={'normal':np.abs(e[1:,:,0]).mean(0),'overall':np.abs(e[1:]).mean((0,2)),
      'response':(2*np.abs(diff[1:])).mean(0),'I_plus':np.maximum(np.abs(e[1:])-np.abs(e[:1]),0).mean((0,2)),
      'common_abs':np.abs(common[1:]).mean(0),'differential_excess':np.maximum(np.abs(diff[1:])-np.abs(common[1:]),0).mean(0)}
    seeds=sorted(set(int(v) for v in md['seed']))
    out={k:[] for k in values}
    for seed in seeds:
        cells={}
        for i in np.flatnonzero(keep & (md['seed']==seed)):
            cells.setdefault((str(md['case'][i]),int(md['scenario'][i])),[]).append(i)
        for k,v in values.items():out[k].append(float(np.mean([v[ix].mean() for ix in cells.values()])))
    return {k:np.array(v) for k,v in out.items()}

def evaluate(selected,seeds,cases,stats,output,cfg,label):
    # Called only after immutable selection/checkpoint hashes have been saved.
    pack=observation.data_for(seeds,cases,list(range(7)))
    np.savez_compressed(output/f'{label}_TARGET_META.npz',y=pack['y'],**pack['md'])
    scores={};per_seed={}
    for arm,group in selected.items():
        errors=[];vectors=[]
        for member in group['members']:
            path=Path(member['checkpoint']);assert digest(path)==member['checkpoint_sha256']
            m=models.make(member['seed']);m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            pred=models.predict(m,pack,stats)
            np.savez_compressed(output/f'{label}_{arm}_{member["seed"]}_PREDICTIONS.npz',pred=pred)
            errors.append(scoring.primary_score(pred,pack))
            vectors.append({stratum:per_seed_metrics(pred,pack,stratum=='continues') for stratum in ['covered_all','continues']})
        scores[arm]={k:float(np.mean([v[k] for v in errors])) for k in errors[0]}
        per_seed[arm]={s:{k:np.mean([v[s][k] for v in vectors],axis=0) for k in vectors[0][s]} for s in vectors[0]}
    comparator='E2u' if 'E2u' in selected else 'E2'
    draws=np.random.default_rng(cfg['bootstrap_rng_E'] if label=='E' else cfg['bootstrap_rng_D']).integers(0,len(seeds),(cfg['bootstrap_draws'],len(seeds)))
    contrasts={}
    for s in ['covered_all','continues']:
        contrasts[s]={}
        for metric in per_seed['R'][s]:
            delta=per_seed['R'][s][metric]-per_seed[comparator][s][metric]
            interval=None
            if len(seeds)>1:
                low,high=np.quantile(delta[draws].mean(1),[.025,.975]);interval=[float(low),float(high)]
            contrasts[s][metric]={'mean':float(delta.mean()),'conditional_ci':interval,'ci_scope':'fixed models; omitted for one-seed smoke'}
    save(output/f'{label}_RESULTS.json',{'model_error_means':scores,'R_minus_control':contrasts,'conditional_on_fixed_models':True,'smoke':cfg['mode']=='smoke','no_training_population_CI':True})
    return contrasts

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.config.read_text(encoding='utf-8-sig'))
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.set_num_interop_threads(2);torch.use_deterministic_algorithms(True)
    environment={'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'scipy':scipy.__version__,'device':'cpu','threads':torch.get_num_threads()}
    if cfg['mode']=='paper_recipe':
        for k,v in cfg['expected_environment'].items():assert environment[k]==v,(k,environment[k],v)
    save(output/'CONFIG.json',cfg);save(output/'ENVIRONMENT.json',environment)
    source_hashes={p.relative_to(HERE).as_posix():digest(p) for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.txt'] and '__pycache__' not in p.parts}
    save(output/'SOURCE_HASHES.json',source_hashes)
    cases=list(events.COVERED) if cfg['covered_cases']=='all' else ['nominal']
    seed_list=lambda key:list(range(cfg[key][0],cfg[key][0]+cfg[key][1]))
    train_seeds,dev_seeds=seed_list('train_physical_seeds'),seed_list('dev_physical_seeds')
    assert not set(train_seeds)&set(dev_seeds)
    pretrain_pack=observation.data_for(train_seeds,cases,[0,1,2,4,5],False)
    predev=observation.data_for(dev_seeds,cases,[0,1,2,4,5],False)
    tx=observation.data_for(train_seeds,cases,[0,1,2,4,5],True)
    dev=observation.data_for(dev_seeds,cases,[0,1,2,4,5],True)
    stats=inputs.train_stats(pretrain_pack);save(output/'NORMALIZATION.json',stats)
    states={};refs={};ref_scores=[];cells=[]
    for seed in cfg['initialization_seeds']:
        f=output/str(seed);f.mkdir()
        backbone,pre_ep=pretrain(pretrain_pack,predev,stats,seed,cfg,f)
        threshold,ref_ep,ref_score=reference(tx,dev,stats,seed,backbone,cfg,f)
        states[seed]=backbone;refs[seed]=threshold;ref_scores.append(ref_score['normal_main'])
        save(f/'PREPARATION.json',{'pretrain_selected_epoch':pre_ep,'reference_selected_epoch':ref_ep,'normal_thresholds_pa':(threshold.flatten()*stats['scale'][0]).tolist()})
        for family in ['R','E2']:
            for kappa in cfg['kappa_grid']:
                cell=train_cell(tx,dev,stats,seed,backbone,threshold,family,kappa,cfg,f/f'{family}_kappa_{kappa:g}')
                cells.append(cell);print(json.dumps({'stage':'TRAIN_DEV_CELL_COMPLETE','seed':seed,'family':family,'kappa':kappa}),flush=True)
    groups=group_cells(cells,cfg)
    nref=float(np.mean(ref_scores)) if cfg['matching_reference_mode']=='fitted' else cfg['matching_reference_pa']
    band=selection.choose(groups,{'normal_reference_pa':nref,'matching_delta_pa':.05*nref})
    upper=max(g['normal_main'] for g in groups) if cfg['upper_budget_mode']=='max_dev_smoke_only' else cfg['upper_budget_pa']
    admitted={f:[g for g in groups if g['family']==f and g['normal_main']<=upper] for f in ['R','E2']}
    chosen={f:min(gs,key=lambda g:(g['response_main'],g['overall_main'],g['kappa_index'])) for f,gs in admitted.items() if gs}
    e_selected={'R':chosen['R'],'E2u':chosen['E2']} if set(chosen)=={'R','E2'} else {}
    frozen={'groups':groups,'D_band_rule':band,'E_upper_budget_pa':upper,'E_selected':e_selected,'config_sha256':digest(output/'CONFIG.json'),'sources':source_hashes,'test_generated':False,'smoke':cfg['mode']=='smoke','full_paper_result_reproduction_verified':False}
    save(output/'FROZEN_BEFORE_TEST.json',frozen)
    frozen_hash=digest(output/'FROZEN_BEFORE_TEST.json')
    results={}
    test_cases=events.CASES if cfg['test_cases']=='all' else cases
    if band['confirm_allowed']:
        results['D']=evaluate({k:v for k,v in band['selected'].items() if k in ['R','E2']},seed_list('test_D_physical_seeds'),test_cases,stats,output,cfg,'D')
    if e_selected:results['E']=evaluate(e_selected,seed_list('test_E_physical_seeds'),test_cases,stats,output,cfg,'E')
    assert digest(output/'FROZEN_BEFORE_TEST.json')==frozen_hash
    save(output/'COMPLETE.json',{'status':'SMOKE_PIPELINE_COMPLETE' if cfg['mode']=='smoke' else 'PAPER_RECIPE_COMPLETE_NOT_AUTOMATICALLY_VALIDATED','stages':['generate','normalize','pretrain','fit_reference','cache_train_threshold','train_R_E2','DEV_select','freeze','evaluate_if_feasible'],'D_selection_status':band['status'],'E_selection_feasible':bool(e_selected),'formal_results_changed':False,'new_independent_confirmation':False,'full_paper_results_reproduced':False,'mode':cfg['mode']})
    print('SMOKE_PIPELINE_COMPLETE' if cfg['mode']=='smoke' else 'PAPER_RECIPE_COMPLETE_NOT_AUTOMATICALLY_VALIDATED',flush=True)

if __name__=='__main__':main()
