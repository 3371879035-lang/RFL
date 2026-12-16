"""Exploratory accounting after the primary blind readout. No new policy is selected; no simulator calls."""
from summarize366 import D,table,group,dump,sums,auc
from pathlib import Path
from collections import defaultdict
import numpy as np
def main():
    Q=group([r for r in table('questions') if r['method']=='consequence'],['source','bout','k'])
    P={(r['source'],r['bout'],r['k'],r['method'],r['rule']):r['which'] for r in table('policies') if r['stage']=='proposed' and r['when']=='n18'}
    src=D.parents[2]/'conditional_bundle_credit_v364'/'run1'/'histories'
    pairs=[];front=[]
    for (i,b,k),z in Q.items():
        with np.load(src/f'{i}_{b}_{k}_6.npz') as H:sizes=np.r_[0,H['mask'].sum(1)]
        with np.load(D.parent/'native'/f'{i}_{b}_ask.npz') as f:
            rr=f['root'];M=np.unpackbits(f[k],axis=1,bitorder='little',count=len(sizes)).astype(bool)
        idx={r:j for j,r in enumerate(rr)};ids=np.array([idx[v['root']] for v in z]);ys=np.array([v['u'] for v in z])
        aa=M[ids];prior=P[i,b,k,'prior','forecast'];emp=P[i,b,k,'consequence','observed'];res=P[i,b,k,'consequence','residual']
        for name,l,r in [('observed-vs-G',emp,0),('residual-vs-G',res,0),('observed-vs-forecast',emp,prior),('residual-vs-forecast',res,prior)]:
            di=aa[:,l].astype(int)-aa[:,r].astype(int);v=di*ys
            pairs.append(dict(source=i,bout=b,k=k,contrast=name,different=int(l!=r),whole_ask_distinct=int(np.any(M[:,l]!=M[:,r])),
                n=len(z),any_informative=sum(v0['useful'] for v0 in z),specific=int(np.count_nonzero(v)),
                pos=int(np.sum(v>0)),neg=int(np.sum(v<0)),actions_differ=int(np.count_nonzero(di))))
        # Both comparison members are defined before each receipt, not selected by later scores.
        reps={}
        for j,v in enumerate(M.T):
            sig=v.tobytes()
            if sig not in reps or (sizes[j],j)<(sizes[reps[sig]],reps[sig]):reps[sig]=j
        sc=np.zeros(len(sizes))
        for t,(j,r) in enumerate(zip(ids,z)):
            options=sorted(reps.values(),key=lambda c:(-round(sc[c],10),sizes[c],c))
            diff=len(options)>1 and M[j,options[0]]!=M[j,options[1]]
            strict=len(options)>1 and sc[options[0]]-sc[options[1]]>1e-10
            front.append(dict(source=i,bout=b,k=k,t=t+1,any=r['useful'],strict=int(strict),separates=int(diff),informative=int(diff and r['u']!=0)))
            sc+=(M[j].astype(int)-int(M[j,0]))*r['u']/r['prob']
    dump('specific_pairs',pairs);dump('frontier_questions',front)
    zz=[]
    for key,rs in group(pairs,['k','contrast']).items():
        ch=[r for r in rs if r['different']]
        zz.append(dict(k=key[0],contrast=key[1],bouts=len(rs),changed=len(ch),meaningful_vs_any=sum(r['any_informative'] for r in ch),
                       specific_receipts=sum(r['specific'] for r in ch),none=sum(r['specific']==0 for r in ch),at_most_one=sum(r['specific']<=1 for r in ch),
                       median=float(np.median([r['specific'] for r in ch])),positive=sum(r['pos'] for r in ch),negative=sum(r['neg'] for r in ch)))
    dump('specific_summary',zz)
    s=[r for r in table('calibration') if (r['inU'] or r['inT']) and r['u']!=0]
    labels=np.array([r['u']>0 for r in s]);zz=[]
    for k1,k2 in [('m','mu'),('old_m','old_mu')]:
        z=np.array([.5*(1+r[k2]/max(r[k1],1e-12)) for r in s]);n,d=auc(z,labels)
        zz.append(dict(model=k1,nonneutral=len(s),positive=int(labels.sum()),negative=int((~labels).sum()),auc=float(n/d),
            predicted_positive=int(np.sum(z>.5)),correct_direction=int(np.sum((z>.5)==labels)),always_loss_correct=int((~labels).sum())))
    dump('direction',zz)
if __name__=='__main__':main()
