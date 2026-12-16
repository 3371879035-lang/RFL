"""Offline audit. Only archived receipts, scores, coefficients and grades."""
from audit534 import *
from verifyPost import winner
from verifyCV import check_source
def aug(x,j,q):
 # Rebuild type from submitted operation length, not from the selection script.
 size=len(q[j]);assert size in (0,1,2) and j>0
 return np.hstack((x,[float(size==1)],*[x[2:4]*(size==k) for k in (2,1,0)]))
def verify_typed(prefix='typed_'):
 plans=raw('post.plan');labs=raw('post.grade')
 foldfit=raw(prefix+'oof.pkl');rr={}
 with np.load(prefix+'post.npz') as co:
  for k in ['r','s','r_summary','s_summary','d']+[a+b for a in 'rsd' for b in ('_none','_all')]:
   vals=[]
   for h,(q,y,_) in zip(plans,labs,strict=True):
    if k not in h['arms']:continue
    u=h['arms'][k];j,x=winner(u['out'],u['q'],h['v']['bit'],None if prefix.startswith('plain') else k,h['r']%4)
    c=q.index(u['q'][j])
    vals.append((h['r']%4,aug(x,j,u['q']) if 'typed' in prefix else x,((y[:,c]==3).sum()-(y[:,0]==3).sum())/32))
   fold,X,targ=map(np.array,zip(*vals))
   assert np.array_equal(targ,foldfit[k]['y'])
   for i in range(4):
    ix=fold!=i;mu=X[ix].mean(0);sd=X[ix].std(0);sd[sd==0]=1
    Z=(X[ix]-mu)/sd
    w=np.linalg.lstsq(np.vstack([Z,np.eye(X.shape[1])*np.sqrt(.05*len(Z))]),np.r_[targ[ix]-targ[ix].mean(),np.zeros(X.shape[1])],rcond=None)[0]/sd
    b=targ[ix].mean()-mu@w
    assert np.allclose(np.r_[b,w],co[k][i],atol=1e-7)
    assert np.allclose(foldfit[k]['oof'][~ix],b+X[~ix]@w,atol=1e-7)
   rr[k]=dict(n=len(targ),mse=np.mean((foldfit[k]['oof']-targ)**2))
 return rr
def validate(m):
 times=[check('post.finish'),check('trial.lock'),check('trial.seal'),read('trial.open')['time'],check('trial.finish')]
 assert times==sorted(times) and read('trial.open')['seal']==sha('trial.seal')
 assert not set(m['post'])&set(m['trial'])
 assert len(m['post'])==32768 and len(m['trial'])==8192
 plans,labels=raw('trial.plan'),raw('trial.grade')
 source=check_source('trial',plans,m['trial'])
 method=read('active/method.json')
 def subset(ids):
  if not len(ids):return dict(n=0,actual=0)
  return dict(n=len(ids),forecast=32*sum(r[0] for r in ids),actual=sum(r[2] for r in ids),
   rescue=sum(r[3] for r in ids),harm=sum(r[4] for r in ids),interval=ci([r[2]/32 for r in ids]) if len(ids)>1 else None)
 ans={}
 verified={p:verify_typed(p) for p in ('typed_','plain_','plain_typed_')}
 modes=read('active/nom.json')
 def block(prefix):
  results={}
  with np.load(prefix+'post.npz') as w,np.load(prefix+'typed_post.npz') as ext,np.load('active/post.npz') as active:
   for arm in list('rsd')+[a+b for a in 'rsd' for b in ('_none','_all')]:
    obs=[]
    for h,(q,y,_) in zip(plans,labels,strict=True):
     if arm not in h['arms']:continue
     assert h['r'] in m['trial'] and y.shape==(32,16) and np.isin(y,[0,1,2,3]).all()
     u=h['arms'][arm]
     j,x=winner(u['out'],q,h['v']['bit'],None if prefix else arm)
     if prefix:u=dict(u,**u['plain'])
     assert q==u['q'] and j==u['j'] and np.allclose(x,u['features'])
     pred=np.mean(w[arm][:,0]+w[arm][:,1:]@x)
     assert np.isclose(x[0]-x[1],u['raw_gain'])
     wins,anchor=y[:,j]==3,y[:,0]==3
     resc=int(np.count_nonzero(wins&~anchor));harm=int(np.count_nonzero(anchor&~wins))
     ty=ext[arm][:,0]+ext[arm][:,1:]@aug(x,j,q)
     obs.append(({'raw':x[0]-x[1],'calibrated':pred,'typed':ty.mean()},resc-harm,resc,harm,('O','B','AB')[len(q[j])]))
    reports={}
    def net(name):return np.array([g if scores[name]>0 else 0 for scores,g,*_ in obs])
    for name in ['typed','calibrated','raw']:
     def group(rows):
      return {s:subset([(scores[name],0,g,r,b) for scores,g,r,b,k in rows if (scores[name]>0)==sign]) for s,sign in [('accept',True),('reject',False)]}
     reports[name]=dict(**group(obs),by_type={t:group([v for v in obs if v[-1]==t]) for t in ('AB','B','O')},vs_raw=ci((net(name)-net('raw'))/32))
    eligible=[k for k in ('calibrated','typed') if reports[k]['reject']['n'] and reports[k]['reject']['actual']<=0 and net(k).sum()>=net('raw').sum()]
    a=max(eligible,key=lambda k:net(k).sum()) if eligible else 'raw'
    selected=modes[arm]==("plain" if prefix else "rank")
    if selected:assert method[arm]==a
    identity=np.zeros_like(w[arm]);identity[:,1]=1;identity[:,2]=-1
    if selected:assert np.array_equal(active[arm],{'raw':identity,'typed':ext[arm],'calibrated':w[arm]}[a])
    results[arm]=dict(selected=a,best=int(net(a).sum()),heldout=len(obs),methods=reports,typed_minus_legacy=ci((net('typed')-net('calibrated'))/32))
  return results
 plain=block('plain_');rank=block('')
 assert set(plain)==set(rank)==set(modes)==set(method)
 for arm in modes:
  mode='plain' if plain[arm]['best']>=rank[arm]['best'] else 'rank'
  assert modes[arm]==mode
  ans[arm]=dict((plain if mode=='plain' else rank)[arm],nomination=mode,alternatives=dict(plain=plain[arm],rank=rank[arm]))
 for suffix in ('','_none','_all'):assert len({ans[a+suffix]['heldout'] for a in 'rsd'})==1
 result=dict(source=source,arms=ans,typed_fit=verified)
 save('trial.audit',result)
 if Path('trial.checked').exists():
  check('trial.checked')
  if Path('T.seal').exists():assert check('trial.checked')<check('T.seal')
 return result
if __name__=='__main__':
 from verifyPost import audit_post
 a=read('roots.json')
 fit=audit_post(a)
 save('fit.audit',fit)
 result=validate(a)
 save('trial.checked',dict(time=__import__('time').time(),files={k:sha(k) for k in ['active/nom.json','trial.finish','trial.audit','fit.audit','active/method.json','active/post.npz']}))
 print('VERIFIED TRAINING SELECT',fit['menus'],sha('trial.audit'))
