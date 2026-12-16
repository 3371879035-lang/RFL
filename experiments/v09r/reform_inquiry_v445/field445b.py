from pathlib import Path
import sys
W=Path(__file__).resolve().parent
PRE=W.parent/'earned_question_v444';sys.path.insert(0,str(PRE))
from inquiry444 import *
from fit444 import Policy
SEED445=44523849; START445={'practice':2720445000000,'blind':2840445000000}; WINDOW445={'practice':16,'blind':6}
def newcases(i,ph,out,ct):
 cfg=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];cfg['seed']=SEED445;cfg['starts'].update(START445);S,lib,ip,early,late=e.old.ev.sameC((cfg,out/'world'),i,None);ag={k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:e.old.ev.oldmodel(i,k) for k in 'UT'}
 for w in range(WINDOW445[ph]):
  panel=S.panel(ph,w,84)[0]
  for k in 'UT':
   z=panel[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];args=(S,cfg,k,z,ref,ph,w,early[k],late[k],e.Null());orig=e.Quiet(*args);tw=[Board(p,*args) for p in P0];rng=np.random.default_rng(SEED445+i*96293+w*491+int(k=='T')*1223+int(ph=='blind')*2473)
   for h in rng.permutation(np.flatnonzero(z['reach']))[:20]:
    h=int(h);r,p=e.old.ordinary(orig,ag[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(r['failed'])
    if p is None:continue
    bo,ep=p;a,*others=[tuple(map(int,v)) for v in r['opts']];b=next((v for v in others if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted((a,b));j=e.Case(orig,r,ep,rules);ties=[];cy=[]
    for t in (0,1):
     ff,rr=j.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],ff['bit']]);cy.append(j.confirm(t,3))
    ct['two_legal']+=1
    if np.all(e.nn(np.asarray(cy))==0):
     ct['enrolled']+=1;src=dict(i=i,k=k,w=w,h=h,root=int(r['rt']),g=r['g'],r=rules,ties=ties,original=e.reduced(bo),x=e.packx(bo,rules,r['g'],ties).tolist());yield src,[e.Case(z0,r,ep,rules) for z0 in tw]
    for z0 in (orig,*tw):clear(z0)

