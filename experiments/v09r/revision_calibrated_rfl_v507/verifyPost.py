"""Independent numerical verification. Uses raw heads + archived decisions, not simulator or policy."""
from audit507 import check,raw,read,sha,ci
from verifyA import verify_episode
import numpy as np

def winner(logits,menu,ax,fixed=None):
 p=1/(1+np.exp(-np.clip(logits.astype('d'),-30.,30.)))
 score=p[:,5]-p[:,6]
 j=int(1+score[1:].argmax()) if fixed is None else fixed;second=np.delete(score[1:],j-1).max()
 features=np.r_[p[j,5:9], score[j]-second,p[j,2]-p[0,2],p[0,2],p[j,2],p[j,:2],p[0,:2],int(ax==1),int(not menu[j]),int(len(menu[j])==2), (j//2)/7,score[1:].std(),p[j,6+ax]]
 return j,features

def diff(a,b):
 return np.delete(a-b,[7,12,13,14,15],axis=-1)
def confirm(a,logits,Q,ax,coef,key):
 j,x=winner(logits,Q,ax)
 assert j==a['j'] and np.allclose(x,a['features']) and np.allclose(x[:4],a['heads'])
 if key.endswith('_summary'):
  d=np.mean(coef[key]@np.r_[1.,x]);leave=d>0
 else:
  sb=a['summary_out']
  _,u=winner(sb,Q,ax,j)
  base=np.r_[1.,u]@coef[key+'_summary'].mean(0)
  dv=diff(x,u)
  z=np.r_[-dv if base>0 else dv,dv]
  rev=coef[key].mean(0)@z-abs(base)
  leave=(base>0)^(rev>0);d=rev if base<=0 else -rev
  assert abs(base-a['base'])<1e-8 and abs(a['revision']-rev)<1e-8
  assert a['match']==(j==winner(sb,Q,ax)[0])
 assert abs(a['delta']-d)<1e-8 and a['pick']==(j if leave else 0)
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

def rebuild(X,y,with_mean=True):
 mu=np.mean(X,axis=0) if with_mean else 0.
 off=y.mean() if with_mean else 0.
 A=X-mu
 rms=np.linalg.norm(A,axis=0)/np.sqrt(len(A))
 rms[rms==0]=1
 mat=np.vstack((A/rms,np.eye(X.shape[1])*np.sqrt(.05*len(X))))
 w=np.linalg.lstsq(mat,np.r_[y-off,np.zeros(X.shape[1])],rcond=None)[0]/rms
 return np.r_[off-mu@w,w] if with_mean else w

def summary_groups(b,rev,good,bad,same):
 def tally(ix):
  sel=ix&(rev>0)
  return dict(n=ix.sum(),flips=sel.sum(),to_accept=(sel&(b<=0)).sum(),
    correct=np.round(32*good[sel].sum()),damage=np.round(32*bad[sel].sum()),
    expected=32*rev[sel].sum(),net=np.round(32*(good-bad)[sel].sum()),
    effect=ci(((good-bad)*(rev>0))[ix]) if ix.sum()>1 else None)
 return dict(same=tally(same),different=tally(~same),all=tally(same|~same))

def audit_post(m):
 t=check('post.lock');b=check('post.seal');c=read('post.open')
 assert t<b<=c['time']<check('post.finish') and b['seal']==sha('post.seal')
 plans=raw('post.plan');labels=raw('post.grade');oof=raw('oof.pkl')
 coef=np.load('post.npz');rows={'r':[],'s':[]};ticks=0;units=[]
 for root,g,label in zip(m['post'],plans,labels,strict=True):
  assert g['r']==root
  ticks+=verify_episode(g['o'],())
  if 'v' in g:ticks+=verify_episode(g['v'],g['a'])
  if label is None:
   assert 'arms' not in g
   continue
  assert g['o']['bit']==0 and g['v']['bit'] in [1,2] and g['v']['executed']!=g['o']['executed']
  Q,Y,n=label;ticks+=n;units.append(root)
  assert Q[0]==g['a'] and Y.shape==(32,len(Q)) and np.isin(Y,[0,1,2,3]).all()
  for k in rows:
   f=g['arms'][k];s=g['arms'][k+'_summary'];menu=f['q'];ax=g['v']['bit']
   assert menu==s['q'] and menu[:2]==[g['a'],()] and len(set(menu))==16
   j,x=winner(f['out'],menu,ax);l,u=winner(s['out'],menu,ax)
   assert j==f['j'] and l==s['j'] and np.allclose(x,f['features']) and np.allclose(u,s['features'])
   _,v=winner(s['out'],menu,ax,j)
   bits=(Y==3).astype(int);d=bits[:,Q.index(menu[j])]-bits[:,0]
   rows[k].append((u,v,diff(x,v),np.mean(bits[:,Q.index(menu[l])]-bits[:,0]),d,j==l))
 folds=np.asarray(units,dtype=np.int64)%4
 rep={}
 for k,L in rows.items():
  u,v,dx,sy,discord,same=map(np.asarray,zip(*L))
  pred=np.zeros((len(L),3))
  def eval_at(test,train):
   w=rebuild(u[train],sy[train]);return w,np.c_[np.ones(test.sum()),v[test]]@w
  for z in range(4):
   tr=folds!=z;w,base=eval_at(~tr,tr)
   assert np.allclose(w,coef[k+'_summary'][z],atol=1e-8)
   tmp=np.zeros(len(L))
   for j in set(range(4))-{z}:
    tmp[folds==j]=eval_at(folds==j,tr&(folds!=j))[1]
   sign=1-2*(tmp>0);use=tr&same
   features=np.c_[sign[:,None]*dx,dx]
   target=(sign[:,None]*discord).mean(1)+abs(tmp)
   a=rebuild(features[use],target[use],False)
   assert np.allclose(a,coef[k][z],atol=1e-7)
   xx=dx[~tr]
   pred[~tr]=np.c_[base,np.c_[(1-2*(base>0))[:,None]*xx,xx]@a-abs(base),w[0]+u[~tr]@w[1:]]
  base,rev,summ=pred.T
  out=discord*(1-2*(base>0))[:,None]
  good,bad=[(out==j).mean(1) for j in (1,-1)]
  for name,val in zip(('base','rev','summary','same','correct','damage'),(base,rev,summ,same,good,bad)):
   assert np.allclose(oof[k][name],val,atol=1e-8)
  rep[k]=summary_groups(base,rev,good,bad,same)
 return dict(sets=rep,roots=len(plans),steps=ticks,eligible=len(units),folds=np.bincount(folds))

def decisions(cases,scores):
 coef=np.load('post.npz');rows=[];strict=0;strict_n=0;strict_pre=0
 for g,proof in zip(cases,scores,strict=True):
  if not proof:continue
  t=g['terminal'];ax=g['receipt']['bit'];menu=t['menu']
  j=confirm(t,t['raw'],menu,ax,coef,'r')
  confirm(t['sinfo'],t['sx'],menu,ax,coef,'r_summary')
  assert t['sinfo']['pick']==t['summary']
  for k in ('ordinary','accessible'):
   arm=t[k];confirm(arm,arm['raw'],arm['menu'],ax,coef,'s')
  assert np.array_equal(t['summary_out'],t['sx'])
  vals=[];n=0
  for f in proof:
   a=f['decisions']['pick'][1]['bit'];v=f['challenger'];verify_episode(v,menu[j]);u=v['bit']
   if t['pick']:assert v==f['decisions']['pick'][-1]
   vals.append([a!=3 and u==3,a==3 and u!=3,a&1 and not u&1,bool(a&2) and not u&2])
   n+=int(j>=3 and j%2==1 and (j//2-1)>=0 and g['coverage'][j//2-1] in f['wins'].get(0,[]))
  strict+=n;strict_n+=int(n>0);strict_pre+=int(n>0 and t['pick']!=0)
  rows.append(dict(root=g['r'],p=t['heads'],obs=np.mean(vals,axis=0),delta=t['delta'],base=t['base'],rev=t['revision'],match=t['match'],j=j,strict=n,axis=ax))
 out=group(rows);out.update(uncalibrated_strict=[strict_n,strict],retained=strict_pre,rows=rows)
 b,r,g,h,s=map(np.array,zip(*[(v['base'],v['rev'],*v['obs'][:2],v['match']) for v in rows]))
 out['revision']=summary_groups(b,r,np.where(b>0,h,g),np.where(b>0,g,h),s)
 return out
