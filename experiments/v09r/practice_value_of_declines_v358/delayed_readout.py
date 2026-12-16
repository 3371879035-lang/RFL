"""Post hoc diagnostic, not used to fit/select: do single-panel zero credits reproduce later?"""
import gzip
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
E=Path(__file__).resolve().parent
ROOT=E.parents[2]
sys.path[:0]=[str(E.parent/'revisable_proposal_v355'),str(ROOT/'src')]
from analyze355 import effect,read
from rfl_practice_value_of_declines_v358 import Memory,unpack
C=read(E/'contract.json')
R=E/'run1'

def sign(x):
    return 'positive' if x>0 else 'negative' if x<0 else 'zero'

def one(i):
    m=Memory(69,C['action_ridge'])
    n=0
    tally=Counter()
    examples={}
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for l in f:
            r=json.loads(l)
            e=r['ev']
            if e=='open':
                if r['ph']!='practice':break
                goals=dict(zip(r['ids'],r['goal']))
            elif e=='practice_seal':
                book=r;roots=r['ids'];index={rid:j for j,rid in enumerate(roots)}
                x=unpack(r['phi'],len(roots));q=np.array(r['q0']);m0=q[:,2]-q[:,0]
                active=np.array([p['take']['L'] for p in r['plan']],int)
                probes=np.asarray(r['probes'],int)
                need=set(roots[j] for j in np.r_[active,probes]);bg={};obs={}
            elif e=='path' and r['r'] in need:
                rid=r['r'];j=index[rid]
                if r['slot'] is None:bg[rid]=r['z']
                elif r['slot']==[1,book['offer'][j]]:obs[j]=effect(bg[rid],r['z'],goals[rid])
            elif e=='learn':
                n+=1
                p=(n-1)%4
                if p==0:
                    weights=[m.theta.copy()];hist=[roots[j] for j in active]
                for j in active:
                    m.add(x[j],obs[j]-m0[j])
                    if p==0:weights.append(m.theta.copy())
                y=np.array([obs[j] for j in probes],int)
                # Keep the *same old* sequence of policies for this quartet.
                d=(m0[probes][None,:]+np.asarray(weights)@x[probes].T>0).astype('i8')
                jumps=np.diff(d,axis=0)
                cr=jumps@y
                if p==0:
                    assert cr.tolist()==r['credit']['L']
                    first=cr;later=np.zeros_like(cr);later_flips=np.zeros_like(cr);ref=n
                else:
                    later+=cr;later_flips+=np.abs(jumps).sum(1)
                tally['first_probe_n' if p==0 else 'later_probe_n']+=len(y)
                if p==3:
                    tally.update(quartets=1,checks=len(hist),first_raw=int(first.sum()),later_raw=int(later.sum()),
                        first_nonzero=int(np.count_nonzero(first)),later_nonzero=int(np.count_nonzero(later)),
                        pooled_nonzero=int(np.count_nonzero(first+later)),later_any_flip=int((later_flips>0).sum()))
                    for j,(c,h) in enumerate(zip(first,later)):
                        k=sign(c)+'_to_'+sign(h)
                        tally[k]+=1
                        if c!=h and h and k not in examples:
                            examples[k]=dict(source=i,quartet_start_block=ref,checked=hist[j],
                                             original=int(c),next_three_total=int(h),later_action_changes=int(later_flips[j]))
                for j in probes:m.add(x[j],obs[j]-m0[j])
    assert n==C['stages'][-1]//C['block'] and n%4==0
    return dict(source=i,tally=tally,examples=examples)

def main():
    assert read(R/'exit.json')['complete']
    with ProcessPoolExecutor(max_workers=C['workers']) as p:rows=list(p.map(one,C['sources']))
    total=Counter()
    for row in rows:total.update(row['tally'])
    with (E/'delayed_readout.json').open('x',encoding='utf8') as f:
        json.dump(dict(scope='Post hoc frozen-policy readout only, no new environment or training decision. Non-overlapping quartets: paid checks in the first block, early panel versus the coming three distinct ordinary panels. Raw signed contributions; unequal panel sizes, no independence claim.',pooled=total,sources=rows),f,ensure_ascii=False,indent=2)
    print(dict(total))
if __name__=='__main__':main()
