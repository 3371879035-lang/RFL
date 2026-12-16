"""Replay deployment with no announcement except the ones actually purchased by this role."""
from pathlib import Path
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
import argparse,json,numpy as np
from policy382 import FeedbackInquiry,ROLES,E
def eq(a,b):assert np.array_equal(a,b)
def run(root):
    cfg=json.loads((root/'start.json').read_bytes())['cfg'];groups=points=response_rows=0
    for i in cfg['sources']:
        for k in ('U','T'):
            t=k+'_'
            for r in ROLES:
                key=t+r
                for candidate in (True,False):
                    learner=FeedbackInquiry(root,i,k,r,candidate=candidate)
                    for v in range(cfg['blind_panels']):
                        d=root/str(i)/f'{v:03}_blind'
                        with np.load(d/'before.npz') as b,np.load(d/'before_new_read.npz') as h,np.load(d/'issued_before_successor.npz') as u,np.load(d/'reached_issued.npz') as l:
                            g=b['goal'];pend=learner.propose(h[t+'core'],g,b[t+'loc_q'],h['order'],h['random'],h['fake_u'])
                            want=r+'_query' if candidate else r+'_used_query';eq(pend.ask,u[t+want]);plan=learner.commit(pend,u[t+'notice'][pend.ask]);eq(plan['command'],u[key+('_cmd' if candidate else '_used')]);groups+=1;points+=len(g)
                            # Compose at the successor actually implied by THIS policy's early action.
                            for f in (0,1):
                                p=t+str(f)+'_';ids=l[p+'ids'];local=np.flatnonzero((plan['command'][ids]==2)==bool(f));sel=ids[local]
                                if not len(sel):continue
                                pp={s:a[sel] for s,a in plan.items()};nat=l[p+'natural'][local];a=learner.respond(pp,l[p+'obs'][local],nat,l[p+'local'][local]);eq(a,np.where(pp['command']==0,nat,l[p+'response'][local]));response_rows+=len(a)
    assert points==response_rows
    return dict(source_batches=groups,early_cases=points,reached_responses=response_rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='run1');arg=p.parse_args();root=E/arg.root;out=root/'deployment_replay.json'
    result=run(root)
    with out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(result)
