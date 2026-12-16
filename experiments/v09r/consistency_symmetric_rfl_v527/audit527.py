"""Stage-sealed audit; stdlib, NumPy, SciPy only. No learner/physics imports."""
from pathlib import Path
import json,pickle,hashlib,sys
import numpy as np
from scipy.stats import t
def read(f):return json.loads(Path(f).read_bytes())
def raw(f):return pickle.loads(Path(f).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(f,r):
 s=json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist())
 if Path(f).exists():assert read(f)==json.loads(s)
 else:Path(f).open('x',encoding='utf8').write(s)
def check(f):
 d=read(f)
 for k,v in d['files'].items():assert sha(k)==v,k
 return d['time']
def chain(tag):
 names=[tag+'.lock' if tag in ('cv','summary') else 'lock'+('Scope' if tag=='S' else tag)+'.json',tag+'.seal',tag+'.open',tag+'.finish']
 a,b,c=map(check,(names[0],names[1],names[3]));op=read(names[2])
 assert a<b<=op['time']<c and op['seal']==sha(names[1])
 return {f:sha(f) for f in names}
def ci(values,m=1):
 x=np.asarray(values,dtype=float);n=len(x);assert n>=2
 s=x.std(ddof=1);q=t.ppf(1-.025/m,n-1)*s/np.sqrt(n)
 return dict(n=n,mean=x.mean(),sd=s,lo=x.mean()-q,hi=x.mean()+q)
def center(x):return x-x.mean(-1,keepdims=True)
def features(v):
 n=len(v['state']);s=np.array(v['state'])
 return [v['bit']%2,v['bit']//2,n/14,len(v['hits'])/14,*(s[0]/6),*(s.sum(0)/n/8),*(s[-1]/8),*[v['request'].count(k)/14 for k in range(4)]]
def envcheck(roots):
 hashes=chain('E')
 rows=raw('E.inputs');p=raw('E.plan')
 assert [v['root'] for v in rows]==roots['E']
 wire=read('wire.json');assert [v['root'] for v in wire]==roots['wire'] and all(v['cases']==54 for v in wire)
 n=len(rows);eq=0;total=0
 for g in rows:
  obs=[(tuple(h['state'][0]),h['request'][0]) for tup in g['history'] for h in tup];eq+=int(len(set(obs))==1)
  total+=sum(len(h['state']) for tup in g['history'] for h in tup)
  cut=obs[0][0][0]+2
  assert g['Q']==[((a,0,l,h,b),) for a in range(1,4) for b in range(4) if b!=a and (a,b)!=(2,3) for l,h in ((-100,cut),(cut+1,100))]
  assert g['swap']==int(sha_num(g['root']))%2
 def get(f):
  u=raw(f);b=np.stack([g[0] for g in u])
  assert b.shape==(n,3,16,16) and b.max()<=3
  return np.array([0,.5,.5,1.])[b].mean(2),sum(g[1] for g in u),np.mean(b==3,axis=2)
 d,nd,_=get('E.discovery');y,ny,both=get('E.grade')
 signs=[];table={};dis=0
 for g,z,w,pair in zip(rows,d,y,p['pairs'],strict=True):
  best=None
  for a,b in [(0,1),(0,2),(1,2)]:
   mat=np.minimum(z[a,:,None]-z[a,None,:],z[b,None,:]-z[b,:,None])
   if mat.max()<.0625:continue
   j,k=np.argwhere(mat==mat.max())[-1].tolist()
   best=max(best or (-1,), (mat.max(),a,b,j,k))
  if best is None:assert pair is None;signs.append(0);continue
  dis+=1;_,a,b,j,k=best;ix=sorted([j,k])
  if g['swap']:ix.reverse()
  assert pair==(a,b,*ix)
  ok=w[a,j]-w[a,k]>=.0625 and w[b,k]-w[b,j]>=.0625
  signs.append((1 if ix[0]==j else -1) if ok else 0)
  kk=str(a)+str(b);table.setdefault(kk,[0,0]);table[kk][0]+=1;table[kk][1]+=int(ok)
 preds=p['pred'];assert preds.shape==(2,n,3,16)
 for arm in (0,1):
  X=np.array([[[1,*features(h),*(features(a) if arm else [])] for h,a in g['history']] for g in rows])
  for fold in range(4):
   ix=np.arange(n)%4==fold
   x=X[~ix].reshape(-1,X.shape[-1])
   w=np.linalg.lstsq(np.vstack([x,np.eye(x.shape[1])]),np.vstack([center(d[~ix]).reshape(-1,16),np.zeros((x.shape[1],16))]),rcond=None)[0]
   assert np.allclose(X[ix]@w,preds[arm,ix],atol=1e-8)
 err=center(y)[None]-preds;ms=(err**2).mean((2,3))
 move=preds[1]-preds[0];align=(2*move*err[0]).mean((1,2));cost=(move**2).mean((1,2))
 assert np.allclose(ms[0]-ms[1],align-cost)
 def score(T):return np.take_along_axis(T[None],preds.argmax(-1)[...,None],-1)[...,0].mean(2)
 wins=score(y);bc=score(both)
 delta=ci(ms[0]-ms[1],3);benefit=ci(wins[1]-wins[0],3)
 gates=dict(public=eq==n,solvable=bool(np.all(y.mean((0,2))>0) and np.all(y.mean((0,2))<1)),forward=signs.count(1)>=32,reverse=signs.count(-1)>=32,relative=delta['lo']>0,choice=benefit['lo']>0)

 def dyn(v):
  X=v['state'];heat=[];fr=short=0
  for x,n,a in zip(X,X[1:],v['submitted']):
   if x[0]+2*a>3:
    dh=n[0]-x[0]-2*a+3;heat.append(dh)
    fr+=int(a>0 and x[4]>0 and dh>0)
   short+=int(a==3 and x[3]>=3 and x[6]>1 and n[5]>x[5]-3)
  return features(v)[12:]+[sum(heat)/(1+len(heat)),fr/14,short/14,sum(not(x[7]&2) for x in X)/14,max(x[0] for x in X)/10]
 X=np.array([[[1,*features(h),*dyn(h),*features(a)[:4],*np.eye(4)[a['bit']],*dyn(a)] for h,a in g['history']] for g in rows])
 disc=np.mean(np.stack([u[0] for u in raw('E.discovery')])==3,axis=2)
 for j,xx in enumerate((X[:,:,:-25],X)):
  for fold in range(4):
   ix=np.arange(n)%4==fold
   u=xx[~ix].reshape(-1,xx.shape[-1]);l=center(disc[~ix]).reshape(-1,16)
   w=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])]),np.vstack([l,np.zeros((u.shape[1],16))]),rcond=None)[0]
   assert np.allclose(xx[ix]@w,p['proc'][j,ix],atol=1e-8)
 u,v=p['proc'];res=center(both)-u;dr=v-u
 change=(2*res*dr).mean((1,2));move2=(dr**2).mean((1,2))
 top=lambda q:np.take_along_axis(both,q.argmax(2)[...,None],-1).squeeze(-1).mean(1)
 proc=dict(summary=(res**2).mean(),full=((res-dr)**2).mean(),align=change.mean(),cost=move2.mean(),gain=ci(change-move2,3),choice=ci(top(v)-top(u)))
 gates['process']=proc['gain']['lo']>0
 return dict(process=proc,hashes=hashes,wire=wire,roots=n,equal=eq,step_counts=[total,nd,ny],discovery=dis,positive=signs.count(1),negative=signs.count(-1),lawpairs=table,utility=y.mean((0,2)),both=both.mean((0,2)),effect=delta,choice=benefit,relative=ms.mean(1),alignment=align.mean(),cost=cost.mean(),top=wins.mean(1),top_joint=bc.mean(1),joint_effect=ci(bc[1]-bc[0]),gates=gates)
def sha_num(r):return hashlib.sha256(str(r).encode()).digest()[0]
def main():
 import os
 check('pilot.lock')
 prev=Path('../final_confirmed_formal_rfl_v526')
 files={str(k):sha(k) for k in prev.rglob('*') if k.is_file()}
 assert files==read('old.json') and len(files)==650
 assert len((prev/'SHA256SUMS.txt').read_text().splitlines())==649
 hist=dict(count=len(files),changes=0,manifest=sha(prev/'SHA256SUMS.txt'),results=sha(prev/'RESULTS.json'))
 save('historical_check.json',hist)
 os.chdir('pilot')
 sys.path.insert(0,str(Path.cwd()))
 from checkChain import checkchain
 from checkMemory import checkmemory
 budgets=[]
 for i in range(1,4):
  os.chdir('rep'+str(i))
  for file in ('cv.lock','cv.seal','cv.finish','cv.fit','frozen.lock'):check(file)
  chain('cv')
  a=read('selection.json')
  assert a['updates_per_fit']==360 and len(set(tuple(x) for x in a['counts'].values()))==1
  for arm in 'rsd':
   f='base_'+arm+'2.npz'
   assert sha(f)==histweight(files, i, f)
   with np.load(f) as base:
    assert sum(base[k].size for k in base if k not in ('temp','private'))==240496
    for final in [arm+'2.npz']+(['off_r2.npz'] if arm=='r' else []):
     with np.load(final) as w:
      for k in base:
       u,v=base[k],w[k]
       if k in ('mix.2.weight','mix.2.bias'):u,v=u[:128],v[:128]
       if k=='mix.4.weight':u,v=u[:,:128],v[:,:128]
       assert np.array_equal(u,v)
  budgets.append(a)
  os.chdir('..')
 for f in ('gradient.finish','compare.lock','chain.seal','memory.lock','memory.seal'):check(f)
 assert read('chain.finish')['time']<read('memory.lock')['time']
 c=checkchain();save('chains.json',c)
 m=checkmemory();save('memory.json',m)
 roots=sum(read('roots.json').values(),[])+sum([read(k+'/roots.json')['marginal'] for k in ['rep1','rep2','rep3']],[])
 assert len(roots)==len(set(roots)) and min(roots)>13981000000000007 and max(roots)<14110000000000000
 passed=all(c['gates'].values()) and all(m['gates'].values())
 decision='ADVANCE_ROBUSTNESS' if passed else 'STOP_PILOT'
 report=dict(audit='VERIFIED',decision=decision,history=hist,development_roots=dict(min=min(roots),max=max(roots),count=len(roots)),budget=budgets,gradient=read('grad.json'),chain=c,memory=m,formal_started=False,stage0_started=False,files={k:sha(k) for k in ('chain.seal','chain.finish','memory.seal','memory.finish','chains.json','memory.json')})
 os.chdir('..')
 target='PILOT.json' if passed else 'RESULTS.json'
 save(target,report)
 print('VERIFIED',decision,sha(target))
def histweight(files,i,f):
 return files[str(Path('../final_confirmed_formal_rfl_v526')/('rep'+str(i))/f)]
if __name__=='__main__':main()
