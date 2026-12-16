"""Exact comparison on all stored native masks, stopping at first mismatch."""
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
masks=arithmetic.scopes(5)


def main():
    checked=0
    for task in c['tasks']:
        for seed in c['seeds']:
            hist=[]
            src=HERE/'run1'/f'{task}_{seed}'/'v245_combination.jsonl.gz'
            with gzip.open(src,'rt',encoding='utf-8') as stream:
                for line in stream:
                    row=json.loads(line);e=row['event']
                    if hist:
                        sources=np.array([z['source'] for z in hist]);actions=np.array([z['action'] for z in hist]);x=np.array(e['source'])
                        delta=np.abs(x[None]-sources);d64=4*np.einsum('nd,sd->sn',delta,masks)
                        equal=(d64[:,None]==d64[None,:])|(~(d64[0]>0))[None,None]
                        equal[0,1:]=~(d64[0]>0);equal[1:,0]=~(d64[0]>0)
                        counts=(((~equal).astype(float)@np.eye(3)[actions])==0).sum(0)
                        expected=np.asarray(row['detail']['scope_multiplicity']);diff=np.argwhere(counts!=expected)
                        checked+=1
                        if len(diff):
                            xf=torch.tensor(x,dtype=torch.float32);sf=torch.tensor(sources,dtype=torch.float32);mf=torch.tensor(masks,dtype=torch.float32)
                            df=4*torch.einsum('qnd,sd->sqn',(xf[None,None]-sf[None]).abs(),mf)[:,0].numpy()
                            details=[]
                            for scope,action in diff:
                                ids=np.where(actions==action)[0]
                                same=np.where(np.all(d64[:,ids]==d64[scope,ids],axis=1))[0]
                                details.append(dict(scope=int(scope),action=int(action),equal_scopes=same.tolist(),masks=masks[same].tolist(),indices=ids.tolist(),f64=d64[same][:,ids].tolist(),f32=df[same][:,ids].tolist(),coordinate_differences=delta[ids].tolist()))
                            out=dict(task=task,seed=seed,episode=row['episode'],step=row['step'],history_size=len(hist),records_checked=checked,details=details,counts64=counts.tolist(),stored_counts=expected.tolist(),new_environment_calls=0,parameter_updates=0)
                            with (HERE/'count_mismatch_all.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
                            print(json.dumps(out,ensure_ascii=False,indent=2));return
                    hist.append(e)
    raise AssertionError('No mismatch on these current-query records; need identify successor-query arithmetic separately.')


if __name__=='__main__':main()
