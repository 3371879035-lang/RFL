"""Replay held contexts using only the observational action interface, after policy freeze."""
from factual444 import *
def authenticate(lock):
 d=loadnew('practice',('X','Z','valid','lc','s','rt','inc','levels','O','y'));p=Practice(d);file=N/'factual'/'chosen.jsonl.gz';assert dig(file)==lock['logged'];hist=lock['history'];ct=Counter();curr=set();rng=np.random.default_rng(44476823)
 with gzip.open(file,'rb') as ff:
  for line in ff:
   a=json.loads(line);f=a['batch'];i,b,t=a['case'],a['b'],a['rep'];ident=(i,b,t);assert ident not in curr and a['root']==d['rt'][i] and hh('batch444:'+str(a['root']))%8==f;curr.add(ident);m=[zero(),zero()] if f==0 else hist[f-1][0];x,ok=p.before(i,b,t);sc=score(m[0],x);pr=.8 if sc>0 else .2;aq=bool(ok and rng.random()<pr);assert abs(sc-a['first'][0])<1.e-11 and a['first'][1:]==[pr,aq];tapes=rng.choice(32,size=8,replace=False);times=rng.integers(128,size=8);assert list(tapes)==a['application_tapes'] and list(times)==a['clock'];far=False
   if aq:
    v,s=p.scout(i,b,t);sq=score(m[1],v);pr1=.8 if sq>0 else .2;far=bool(rng.random()<pr1);assert s==a['left_read'] and abs(sq-a['second'][0])<1.e-11 and a['second'][1:]==[pr1,far]
   else:assert a['left_read'] is None and a['second'] is None
   act=int(aq)+int(far);assert act==a['route'];r,used,seen=p.settle(i,b,t,act,tapes,times);assert r==a['committed'] and used==a['actually_used'] and seen==a['actually_seen'];ct['decisions']+=1;ct['visible_uses']+=8
 assert len(curr)==4*len(d['rt']);return ct
def main():
 z=N/'factual';lk=rd(z/'lock.json');aud=rd(N/'audit.json');assert lk['utc']<rd(N/'blind'/'done.json')['utc'];training=authenticate(lk)
 d=loadnew('blind',('rt','X','Z','valid','lc','inc','levels','O','y','field','routes'));from run444 import METH
 rt=d['rt'];nr,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);m=len(nr);w=1/ct[iv];n=len(rt);ar=np.arange(n)[:,None,None];br=np.arange(2)[None,:,None];Y=d['y'].mean(2);I=Y[ar,br,d['inc'][:,None,None]];V=d['valid'];sp=V.shape;X=d['X'][...,0,:];Z=np.concatenate((d['Z'][...,0,:],d['lc'][...,None]/B),axis=-1);idx=np.random.default_rng(44422309).integers(m,size=(2400,m))
 def stat(x):
  a=np.bincount(iv,weights=np.broadcast_to(x,sp).mean((1,2))*w);return [a.mean(),*np.quantile(a[idx].mean(1),[.025,.975])]
 def policy(m):
  ask=V&(predict_head(m[0],X,np.zeros(sp))>0);r=ask.astype(int);r[ask]+=(predict_head(m[1],Z[ask],np.zeros(int(ask.sum())))>0).astype(int);p=d['O'].copy()
  for k in (1,2):use=r==k;p[use]=d['levels'][...,0,k-1,:][use]
  return r,p
 def pack(r,p):
  g=Y[ar,br,p[...,0]]-I;return dict(r=r,p=p,c=p[...,1],y=g,a=(1-p[...,1]/128.)*g)
 states={}
 for count in (1,2,4,8):
  for j,key in enumerate(('factual','mismatched')):
   nm=key+str(count);states[nm]=pack(*policy(lk['history'][count-1][j]))
 for i,k in enumerate(METH):
  if k in ('ordinary','joined','only_left','always_full','mask_left','mask_full'):states[k]=pack(d['routes'][...,i],d['field'][...,i,:])
 r=states['factual8']['r'];p=d['O'].copy()
 for k in (1,2):
  use=r==k;p[use]=d['levels'][...,2,k-1,:][use]
 states['masked_given_factual_route']=pack(r,p)
 def diff(a,b):
  a=states[a];b=states[b];g=a['y']-b['y'];return dict(area=stat(a['a']-b['a']),future=stat(g),steps=stat(a['c']-b['c']),different_route=int((a['r']!=b['r']).sum()),different_nom=int((a['p'][...,2]!=b['p'][...,2]).sum()),different_final=int((a['p'][...,0]!=b['p'][...,0]).sum()),help_tie_hurt=[int(k.sum()) for k in (g>0,g==0,g<0)])
 out={k:dict(route=np.bincount(s['r'].ravel(),minlength=3),mean_steps=stat(s['c']),area=stat(s['a']),future=stat(s['y'])) for k,s in states.items()};cm={k+'__ordinary':diff(k,'ordinary') for k in states if k.startswith('factual') or k.startswith('mismatched')}
 for k in ('mismatched8','factual1','factual4','joined','masked_given_factual_route'):cm['factual8__'+k]=diff('factual8',k)
 wr(z/'result.json',dict(roots=m,visits=int(V.size),lock_time=lk['utc'],field_start=rd(N/'blind'/'start.json')['utc'],field_end=rd(N/'blind'/'done.json')['utc'],training_audited=training,arms=out,contrasts=cm,scope='reward-censored, prequential replay; observations and bills from real paid trajectories; no new independent online agent or env samples'));print(enc(dict(actions=out['factual8']['route'],ordinary=cm['factual8__ordinary'],controlled=cm['factual8__mismatched8'])),flush=True)
if __name__=='__main__':main()
