"""Locate the first saved multiplicity mismatch; no learner/world execution."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import gzip,json
from pathlib import Path
import numpy as np
import torch
import arithmetic

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)
c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
hist=[];errors={k:[] for k in ('joint','outcome','mean')};keys=[]
src=HERE/'run1'/f"delayed_{c['seeds'][0]}"/'v245_combination.jsonl.gz'
found=None
with gzip.open(src,'rt',encoding='utf-8') as stream:
    for line in stream:
        row=json.loads(line);e=row['event']
        if hist:
            r=arithmetic.read([e['source']],hist,errors,keys,'combination',c['model'],c['adaptation'])
            expected=np.asarray(row['detail']['scope_multiplicity']);diff=np.argwhere(r['counts'][:,0]!=expected)
            if len(diff):
                masks=arithmetic.scopes(5);sources=np.array([z['source'] for z in hist]);actions=np.array([z['action'] for z in hist]);x=np.array(e['source'])
                delta=np.abs(x[None]-sources);d64=4*(masks@delta.T)
                xf=torch.tensor(x,dtype=torch.float32);sf=torch.tensor(sources,dtype=torch.float32);mf=torch.tensor(masks,dtype=torch.float32)
                df=4*torch.einsum('qnd,sd->sqn',(xf[None,None]-sf[None]).abs(),mf)[:,0].numpy()
                ds=[]
                for scope,action in diff:
                    ids=np.where(actions==action)[0]
                    same=np.where(np.all(d64[:,ids]==d64[scope,ids],axis=1))[0]
                    ds.append(dict(scope=int(scope),mask=masks[scope].tolist(),action=int(action),indices=ids.tolist(),equal_scopes=same.tolist(),equal_masks=masks[same].tolist(),f64=d64[same][:,ids].tolist(),f32=df[same][:,ids].tolist(),deltas=delta[ids].tolist()))
                found=dict(seed=c['seeds'][0],episode=row['episode'],step=row['step'],history_size=len(hist),differences=ds,stored_counts=expected.tolist(),numpy_counts=r['counts'][:,0].tolist(),new_environment_calls=0,parameter_updates=0)
                break
        hist.append(e)
        for key,field in [('joint','score'),('outcome','outcome_score'),('mean','mean_score')]:errors[key].append(row['detail'][field]['error'])
        keys.append(row['detail']['profile_before'])
with (HERE/'count_mismatch.json').open('x',encoding='utf-8') as f:json.dump(found,f,ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in found.items() if k not in ('stored_counts','numpy_counts')},ensure_ascii=False,indent=2))
