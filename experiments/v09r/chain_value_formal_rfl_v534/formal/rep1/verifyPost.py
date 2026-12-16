"""Independent numerical verification. Uses raw heads + archived decisions, not simulator or policy."""
from audit534 import check,raw,read,sha,ci
from verifyA import verify_episode
import numpy as np

from pathlib import Path
from functools import lru_cache
@lru_cache(None)
def co():return dict(np.load('rank.npz'))
def winner(logits,menu,ax,arm=None,fold=None):
 p=1/(1+np.exp(-np.clip(logits.astype('d'),-30.,30.)))
 score=p[:,5]-p[:,6]
 if arm and Path('rank.npz').exists():
  z=p[1:][:,[5,6,6+ax,9-ax,ax-1,2-ax,2] if ax in (1,2) else [5,6,7,8,0,1,2]]
  w=co()[arm]
  score[1:]+=(z-z.mean(0))@(w.mean(0) if fold is None else w[fold])
 j=int(1+score[1:].argmax());second=np.sort(score[1:])[-2]
 features=np.r_[p[j,5:9], score[j]-second,p[j,2]-p[0,2],p[0,2],p[j,2],p[j,:2],p[0,:2],int(ax==1),int(not menu[j]),int(len(menu[j])==2), (j//2)/7,score[1:].std(),p[j,6+ax] if ax in (1,2) else .5*(p[j,7]+p[j,8])]
 return j,features

def confirm(a,logits,Q,ax,coef,arm):
 plain=Path('active/nom.json').exists() and read('active/nom.json').get(arm)=='plain'
 j,x=winner(logits,Q,ax,None if plain else arm)
 assert j==a['j'] and np.allclose(x,a['features']) and np.allclose(x[:4],a['heads'])
 if coef.shape[1]==26:
  flags=np.array([int(len(Q[j])==k) for k in (2,1,0)])
  x=np.r_[x,flags[1],np.outer(flags,x[2:4]).ravel()]
 d=float(np.mean(coef[:,0]+coef[:,1:]@x))
 assert abs(a['delta']-d)<1e-8 and a['pick']==(j if d>0 else 0)
 return j

def summarize(r):
 if not r:return dict(n=0)
 p=np.array([x['p'] for x in r]);obs=np.array([x['obs'] for x in r])
 raw=p[:,0]-p[:,1];cal=np.array([x['delta'] for x in r])
 true=obs[:,0]-obs[:,1]
 return dict(n=len(r),pred_heads=p.sum(0)*32,observed=np.rint(obs.sum(0)*32).astype(int),
     estimated=32*np.sum(raw),calibrated=32*np.sum(cal),actual=round(32*np.sum(true)),
     raw_mse=((raw-true)**2).mean(),cal_mse=((cal-true)**2).mean(),interval=ci(true) if len(r)>1 else None)

def group(r):
 used=[v for v in r if v['delta']>0]
 def bins(z,key):
  z=sorted(z,key=key)
  return [summarize([z[i] for i in ids]) for ids in np.array_split(np.arange(len(z)),4)]
 return dict(all=summarize(r),used=summarize(used),kept=summarize([v for v in r if v['delta']<=0]),
  uncensored_quartiles=bins(r,lambda v:v['delta']),accepted_quartiles=bins(used,lambda v:v['delta']),
  raw_quartiles=bins(r,lambda v:v['p'][0]-v['p'][1]))

def audit_post(m,prefix=''):
 t=check('post.lock');b=check('post.seal');c=read('post.open')
 assert t<b<=c['time']<check('post.finish') and c['seal']==sha('post.seal')
 plans=raw(prefix+'post.plan');labels=raw(prefix+'post.grade');foldfit=raw(prefix+'oof.pkl')
 coef=np.load(prefix+'post.npz');keys=['r','s','r_summary','s_summary','d']
 from verifyCV import check_source
 stats=check_source('post',plans,m['post'])
 if 'trial' not in m:assert sha('active/post.npz')==sha('post.npz')
 if 'trial' in m:
  keys+=[a+b for a in 'rsd' for b in ('_none','_all')]
  from rankcheck import check_rank
  check_rank(plans,labels)
 rows={k:[] for k in keys}
 for a in stats:stats[a]['steps']=0
 for g,label in zip(plans,labels,strict=True):
  arm=g['arm'];assert g['l']==0
  Q,Y,n=label;stats[arm]['steps']+=n
  assert Q==g['q'] and Y.shape==(32,16) and np.isin(Y,[0,1,2,3]).all()
  for k in keys:
   if k not in g['arms']:continue
   cand=g['arms'][k];menu=cand['q'];assert menu[:2]==[g['a'],()] and len(set(menu))==16
   j,x=winner(cand['out'],menu,g['v']['bit'])
   assert j==cand['j'] and np.allclose(x,cand['features'])
   if 'trial' in m:j,x=winner(cand['out'],menu,g['v']['bit'],k,g['r']%4)
   col=Q.index(menu[j]);a=Y[:,0];u=Y[:,col]
   y=[np.mean(v) for v in [(a!=3)&(u==3),(a==3)&(u!=3),((a&1)>0)&((u&1)==0),((a&2)>0)&((u&2)==0)]]
   rows[k].append(dict(x=x,p=x[:4],obs=y,fold=g["r"]%4))
 reports={}
 for k in keys:
  s=rows[k];folds=np.array([t["fold"] for t in s]);X=np.stack([v['x'] for v in s]);y=np.array([v['obs'][0]-v['obs'][1] for v in s])
  assert np.array_equal(foldfit[k]['y'],y)
  for z in range(4):
   keep=folds!=z
   # Recompute in original units with a diagonal variance penalty.
   mu=X[keep].mean(0);D=X[keep]-mu
   sd=np.std(X[keep],axis=0);sd[sd==0]=1
   Z=D/sd
   w=np.linalg.lstsq(np.vstack([Z,np.eye(Z.shape[1])*np.sqrt(.05*len(Z))]),np.r_[y[keep]-y[keep].mean(),np.zeros(Z.shape[1])],rcond=None)[0]/sd
   assert np.allclose(np.r_[y[keep].mean()-mu@w,w],coef[k][z],atol=1e-7)
   for i in np.flatnonzero(~keep):
    s[i]['delta']=y[keep].mean()+(X[i]-mu)@w
    assert abs(s[i]['delta']-foldfit[k]['oof'][i])<1e-7
  reports[k]=group(s)
 return dict(sets=reports,arms=stats,menus=len(plans))

def decisions(cases,scores):
 coef=np.load('active/post.npz');rows=[];strict=0;strict_n=0;strict_pre=0
 for g,proof in zip(cases,scores,strict=True):
  if not proof:continue
  t=g['terminal'];ax=g['receipt']['bit'];menu=t['menu']
  j=confirm(t,t['raw'],menu,ax,coef['r'],'r')
  confirm(t['sinfo'],t['dx'],menu,ax,coef['d'],'d')
  assert t['sinfo']['pick']==t['summary']
  arm=t['reverse'];confirm(arm,arm['raw'],arm['menu'],ax,coef['r'],'r')
  for k in ('ordinary','accessible','topstrong'):
   arm=t[k];confirm(arm,arm['raw'],arm['menu'],ax,coef['s'],'s')
  vals=[];n=0
  for f in proof:
   a=f['decisions']['pick'][1]['bit'];v=f['challenger'];verify_episode(v,menu[j]);u=v['bit']
   if t['pick']:assert v==f['decisions']['pick'][-1]
   vals.append([a!=3 and u==3,a==3 and u!=3,a&1 and not u&1,bool(a&2) and not u&2])
   n+=int(j>=3 and j%2==1 and (j//2-1)>=0 and g['coverage'][j//2-1] in f['wins'].get(0,[]))
  strict+=n;strict_n+=int(n>0);strict_pre+=int(n>0 and t['pick']!=0)
  rows.append(dict(root=g['r'],p=t['heads'],obs=np.mean(vals,axis=0),delta=t['delta'],j=j,strict=n,axis=ax))
 out=group(rows);out.update(uncalibrated_strict=[strict_n,strict],retained=strict_pre,rows=rows)
 return out
