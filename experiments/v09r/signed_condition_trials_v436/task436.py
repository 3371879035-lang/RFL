from pathlib import Path
import os,sys,json,gzip,hashlib,time
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HOME=Path(__file__).resolve().parent;PRE=HOME.parent/'active_clause_experiments_v435';sys.path.insert(0,str(PRE))
import env435 as e
import numpy as np
from collections import Counter
rd,wr,dig,enc=e.rd,e.wr,e.digest,e.encode;ED=e.EDGES;D=e.DECODE;V=D[:,0]-D[:,1];SEED=43617821;ST={'practice':1081143600000,'blind':1102143600000};W={'practice':18,'blind':6};SIZ=27
def ctx(a,r,d):
 j=d//2;t,fr,to=r[j];v=np.zeros(SIZ,'f4')
 if len(a['sub'])<=t:return v
 ob=np.array(a['tr'][t][0][1:9],float);prev=np.array(a['tr'][t-1][0][1:9],float);q=int(a['sub'][t]);assert q in range(4)
 v[:2]=[1,int(q==fr)];v[2:10]=np.tanh(ob/4);v[10:18]=np.tanh((ob-prev)/3);v[18+q]=1;v[22+int(a['tr'][t-1][2])]=1;v[26]=int(r[1-j][0]<t and a['opp'][1-j]);return v
def hist_masks():
 a=np.ones((4,9,12),bool);a[:,(0,8),:]=False
 for d in range(4):
  for y in range(9):
   for m in range(12):
    if (m//3==0 and (y!=4 or m%3!=1)) or (d//2==1 and m%3!=1):a[d,y,m]=False
 return a
def physically_valid(z,s):
 return bool(np.all(((z%12)//3!=0)==s[...,1].astype(bool)) and np.all(hist_masks().reshape(4,108)[np.arange(4),z]))
def setup(i,phase,out):
 c=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'].update(ST)
 S,lib,ip,early,late=e.old.ev.sameC((c,out/'world'),i,None)
 return c,S,lib,ip,early,late,{k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:e.old.ev.oldmodel(i,k) for k in 'UT'}
def cases(i,phase,out,ct):
 c,S,lib,ip,early,late,L,prev=setup(i,phase,out);isfield=phase=='blind'
 for w in range(W[phase]):
  zs,_,_,_,_=S.panel(phase,w,84)
  for k in 'UT':
   z=zs[k];ref,_=e.old.ev.V.public_rule(z,lib[k],ip[k]);B=e.Quiet(S,c,k,z,ref,phase,w,early[k],late[k],e.Null());rng=np.random.default_rng(SEED+i*100019+w*257+int(k=='T')*811+isfield*1151)
   for h in rng.permutation(np.flatnonzero(z['reach']))[:24]:
    h=int(h);r,p=e.old.ordinary(B,L[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(r['failed'])
    if p is None:continue
    bo,ep=p;a, *rest=[tuple(map(int,x)) for x in r['opts']];b=next((s for s in rest if s[0]!=a[0]),None)
    if b is None:continue
    rules=sorted((a,b));j=e.Case(B,r,ep,rules);u=[];c0=[]
    for t in (0,1):
     rf,rr=j.obs(t,(0,3));u.append([rr[0]['bit'],rr[3]['bit'],rf['bit']]);c0.append(j.confirm(t,3))
    ties=bool(np.all(V[c0]==0));ct['two_actions']+=1;ct['ties']+=int(ties)
    if ties or not isfield:
     ct['enrolled']+=1;yield dict(i=i,k=k,w=w,h=h,root=r['rt'],g=r['g'],r=rules,ties=u,tied=ties,x=e.packx(bo,rules,r['g'],u).tolist(),original=e.reduced(bo)),j
    B.cache.clear();B.re.clear();B.ro.clear()
   ct.update({'physical_'+a:n for a,n in B.ct.items()})
def full(j,t):
 z,c=j.factorial(t);s=np.asarray([ctx(j.run(t,a),j.rules,d) for d,(a,b) in enumerate(ED)],'f2');return s,z,c

