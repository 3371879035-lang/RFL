import numpy as np
from actor423 import prep,engine,routes,choose,ORD
from actor422 import apply,features
from parent422 import issue,D
def card(B,Y,p,tok,x,inc,models,oldweights,coin):
 oc=issue(B,p,tok,x,oldweights,coin);s=prep(B,Y,p,tok,x,inc,oc['mine']);base,j=s['base'],s['j'];E={n:engine(s,models[n],n) for n in ('rank','sign','incident')};q,r,val=choose(E['rank'],base,j);qs,rs,vs=choose(E['sign'],base,j);qi,ri,vi=choose(E['incident'],base,j);m=E['rank'];rm=routes(np.broadcast_to(m['sign'][:,None],m['mu'].shape),base)[0];rp=routes(np.broadcast_to(m['u'],m['mu'].shape),base)[0];mass=m['mass'];preB=np.divide((m['mu']*mass[...,None]).sum(2),mass.sum(2)[...,None],out=np.broadcast_to(m['u'],(2,2,2)).copy(),where=mass.sum(2)[...,None]>0);rb=routes(np.broadcast_to(preB[:,:,None,:],m['mu'].shape),base)[0];oldq=oc['q']
 def mk(question,route,bit):return [int(question),route[question].tolist(),bit]
 def old(a):
  b=oc['arms'][a];return [b[0],b[1],'i' if b[2]=='mine' else 'n']
 def replace_old(qq):return old('always_repeat' if qq==j else 'always_other')
 arms=dict(new=mk(q,r,'r'),sameq_mask=mk(q,rm,'n'),sameq_noreceipt=mk(q,rp,'n'),sameq_onlyprocess=mk(q,rb,'r'),sameq_trainedsign=mk(q,rs,'n'),sign=mk(qs,rs,'n'),incident=mk(qi,ri,'i'),sameq_incident=mk(q,ri,'i'),old=old('new'),oldq_new=mk(oldq,r,'r'),newq_old=replace_old(q),repeat=mk(j,r,'r'),other=mk(1-j,r,'r'),empirical=old('uniform_empirical'))
 # Empirical routes are q-specific; old arm newq_empirical only binds the old q.
 cc=p['cnt'].copy();cc[j,s['v']]+=1.;emp=np.empty((2,2,5,2))
 for a in (0,1):
  for v in range(5):
   cp=cc.copy();cp[a,v]+=1;emp[a,:,v]=np.divide(cp@np.arange(-2,3),cp.sum(-1),out=np.zeros(2),where=cp.sum(-1)>0)
 arms['sameq_empirical']=mk(q,routes(emp,base)[0],'n')
 def locks(rts,mass):
  possible=[set(np.asarray(rts[a])[np.asarray(mass[a])>1e-12].ravel().tolist()) for a in (0,1)]
  return [int(next(iter(y))) if len(y)==1 else -9 for y in possible]
 oldr=[replace_old(a)[1] for a in (0,1)];ol=locks(oldr,oc['pm']);nl=locks(r,mass)
 # A question does not change the prior by itself.
 errs=[np.max(abs((e['mass'][...,None]*e['mu']).sum((1,2))-e['u'][None,:])) for e in E.values()];assert max(errs)<3e-6
 return dict(first=p['s'],J=p['J'],j=j,q=q,oldq=oldq,signq=qs,incidentq=qi,base=base,inc=int(inc),own=p['own'],hv=oc['h'],lv=oc['l'],v4=s['v']-2,rule=s['rules'],oldrule=s['oldrule'],scores=s['scores'],oldlocks=ol,newlocks=nl,arms=arms,pi=m['pi'].tolist(),u=m['u'].tolist(),Uh=m['val'].tolist(),mass=m['mass'].tolist(),posterior=m['post'].tolist(),mu=m['mu'].tolist(),sg=m['sign'].tolist(),vquery=val.tolist(),sign_pi=E['sign']['pi'].tolist(),sign_u=E['sign']['u'].tolist(),sign_ph=E['sign']['ph'].tolist(),sign_mu=E['sign']['sign'].tolist(),old_u=oc['prior'],old_mu=oc['post'],order=ORD.tolist(),coherence=max(errs))
def reply(B,card,a,v,x):
 q,rt,method=a;rule=card['rule'][q] if method=='r' else card['oldrule'] if method=='i' else []
 b=int(apply(features(x,B.features,B.cuts),rule)) if method!='n' else 0;return int(rt[b][v])
def verify(B,c,tar,t):
 from public422 import process
 from source423 import token
 s=c['first'];g=[tar[s],tar[1-s]];X=[process(t,a) for a in g];V=[int(D[token(t,a)]) for a in g];bits=[[int(apply(features(x,B.features,B.cuts),rule)) for x,rule in zip(X,rules)] for rules in (c['rule'],[c['oldrule']]*2)];return V,bits,{k:reply(B,c,v,V[v[0]],X[v[0]]) for k,v in c['arms'].items()}
