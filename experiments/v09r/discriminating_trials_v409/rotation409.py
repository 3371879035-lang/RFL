"""Prespecified rotating first query / two personal tests / five out-of-sample visits. No simulation or parameter updates."""
from pathlib import Path
import os,sys
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
P=Path(__file__).resolve().parent;V8=P.parent/'practice_allocation_v408';V7=P.parent/'sleep_lessons_v407';sys.path[:0]=[str(V8),str(V7)]
from inquiry409 import Bank
from history409 import symbol
from learner407 import design,model
from portable408 import Policy
from audit407 import j,write,sha
import numpy as np,gzip,json,itertools
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
PAIRS=[np.array(list(itertools.combinations([k for k in range(8) if k!=i],2)),int).T for i in range(8)]
def payoff(U,G):
 ans=[]
 for i,(a,b) in enumerate(PAIRS):
  rem=(U.sum(0)-U[i]-U[a]-U[b])/5;gr=(G.sum(0)-G[i]-G[a]-G[b])/5;keep=(U[a]+U[b])>0;keep3=U[i]+U[a]+U[b]>0
  ans.append([v.mean(0) for v in (keep*rem,keep*gr,keep,keep3*rem,keep3*gr,keep3)])
 return np.array(ans) # first tape, comparison, action
def oldnom(p,v,q,initial):
 out=[]
 for o in initial[:,q]:
  post=p[q,:,o[0]];first=post[0]/post.sum();s=v@np.array([first,1-first]);s[q]=.5*(s[q]+o[1]);out.append(int(s.argmax()))
 return np.array(out)
def one(args):
 out,i=args;st=j(out/'start.json');src=P/st['A'];models={k:Bank.load(src/'models'/str(i)/(k+'.npz')) for k in 'UT'};prev={k:Policy(V8/'feedback408',i,k) for k in 'UT'}
 R=defaultdict(Counter);C=defaultdict(Counter);cross=Counter();numeric=defaultdict(Counter);norm=lambda y:float(np.mean(y));nst=0
 weight={}
 for k in 'UT':
  with np.load(out/'models'/str(i)/(k+'_teacher.npz')) as f:weight[k]=f['w']
 for d in sorted((out/'capture'/str(i)).glob('*_blind')):
  first={}
  with gzip.open(d/'native.jsonl.gz','rb') as f:
   for l in f:
    if b',"ordinary","episode",' in l:
     v=json.loads(l);assert v[5]==-1;first[v[0],v[4]]=v[9]
  cards=j(d/'cards.json')
  for k in 'UT':
   W=prev[k].prepare(cards[k])
   for r in j(d/(k+'_cases.json')):
    if 'opts' not in r:continue
    nst+=1;tr=first[k,r['h']];o=r['opts'];g=r['g'];s=models[k].from_public(tr,g,o);pr=r['promise'];assert s.digest()==pr['digest'];qs=pr['q'];tar=np.array([[z['y'][str(q)] for q in range(6)] for z in r['future']],int);assert tar.shape==(8,6,3)
    U=tar[:,:,1];G=tar[:,:,2];outcome=(5*tar[:,:,0]+tar[:,:,1]+2)*3+tar[:,:,2]+1;val=payoff(U,G);ii=np.arange(8);direct=s.direct;dm=np.full(8,direct,int);qq=np.arange(6)[None,:];N=s.cond[qq,outcome];yq=val[ii[:,None],0,N]
    stable=np.einsum('r,rqo,ra->qoa',s.w,s.p,s.v-s.v[:,s.direct,None],optimize=True).max(2).sum(1);assert np.max(abs(stable+s.prior.max()-s.qval))<1.e-12
    for tag,tq in (('decision_value',int(stable.argmax())),('learned',int((stable+s.f@weight[k]).argmax()))):
     oq=qs[tag];y=float(r['credit'][tq]-r['credit'][oq]);dy=float(yq[:,tq].mean()-yq[:,oq].mean());numeric[tag].update(n=1,changed=int(tq!=oq),zero_analytical=int(stable.max()==0),native_gain=y,win=int(y>0),loss=int(y<0),rot_gain=dy)
    scale={};ss={};zq=qs['learned'];so=outcome[:,zq];changed=np.repeat(s.prior[None,:],8,axis=0);changed[:,zq]=s.joint[zq,so,zq]/s.marg[zq,so];alone=changed.argmax(1)
    noms={k:N[:,qs[k]] for k in ('learned','decision_value','information','uniform')};noms.update(mask_receipt=dm,self_only=alone,direct_repeat=dm)
    p,v=model(W,design(tr,g,o))
    for name,n in [('legacy4',4),('legacy6',6)]:noms[name]=oldnom(p[:n],v[:n],qs[name],tar)
    for name,a in noms.items():
     off=3 if name=='direct_repeat' else 0;v0=val[ii,off,a];scale[name]=norm(v0);ss[name]=v0
     R[name].update(n=1,value=norm(v0),goal=norm(val[ii,off+1,a]),retention=norm(val[ii,off+2,a]),changed=int(np.sum(a!=direct)),positive=int(v0.mean()>1e-12),negative=int(v0.mean()<-1e-12))
    scale['exact_random']=norm(yq);ss['exact_random']=yq.mean(1);R['exact_random'].update(n=1,value=norm(yq),goal=norm(val[ii[:,None],1,N]),retention=norm(val[ii[:,None],2,N]),changed=float(np.sum(N!=direct)/6),positive=int(yq.mean()>1e-12),negative=int(yq.mean()<-1e-12))
    for name,y in scale.items():
     if name=='learned':continue
     delta=scale['learned']-y;C['learned-'+name].update(n=1,sum=delta,win=int(delta>1e-12),loss=int(delta< -1e-12),tie=int(abs(delta)<=1e-12))
    observed=N[:,zq];sw=observed!=direct;other=sw&(observed!=zq);dval=ss['learned']-ss['mask_receipt'];vs=ss['learned']-ss['self_only'];unalike=observed!=alone;best=yq.mean(0)
    cross.update(n=1,virtual_first=8,changed=int(sw.sum()),changed_to_unprobed=int(other.sum()),unprobed_better=int(((dval>1e-12)&other).sum()),unprobed_worse=int(((dval< -1e-12)&other).sum()),unprobed_ties=int(((np.abs(dval)<=1e-12)&other).sum()),unprobed_value=float(dval[other].sum()),different_from_self=int(unalike.sum()),self_better=int(((vs< -1e-12)&unalike).sum()),cross_better=int(((vs>1e-12)&unalike).sum()),cross_tie=int(((np.abs(vs)<=1e-12)&unalike).sum()),query_matters=int(np.ptp(best)>1e-12),max_query=best.max(),min_query=best.min(),exact_random=best.mean(),best_learned=int(np.ptp(best)>1e-12 and abs(best.max()-best[zq])<=1e-12))
 return dict(i=i,n=nst,roles=R,pairs=C,cross=cross,numerical=numeric)
def main():
 run=sys.argv[1];out=P/run;st=j(out/'start.json');decl=j(P/'rotation_issued.json');assert sha(P/'ROTATION.md').lower()==decl['protocol_sha256'].lower() and not decl['formal_BC_exists'];assert j(out/'exit.json')['complete']
 with ProcessPoolExecutor(min(6,len(st['sources']))) as ex:rr=list(ex.map(one,[(out,i) for i in st['sources']]))
 write(out/'rotation.json',dict(sources=rr,declared=decl,new_simulations=0));print([(s['i'],s['n']) for s in rr])
if __name__=='__main__':main()

