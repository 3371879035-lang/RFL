"""Offline audit. Only archived receipts, scores, coefficients and grades."""
from audit524 import *
from verifyPost import winner
from verifyCV import check_source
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
 with np.load('post.npz') as w,np.load('active/post.npz') as active:
  for arm in 'rsd':
   obs=[]
   for h,(q,y,_) in zip(plans,labels,strict=True):
    if h['arm']!=arm:continue
    assert h['r'] in m['trial'] and y.shape==(32,16) and np.isin(y,[0,1,2,3]).all()
    u=h['arms'][arm]
    j,x=winner(u['out'],q,h['v']['bit'])
    assert q==u['q'] and j==u['j'] and np.allclose(x,u['features'])
    pred=np.mean(w[arm][:,0]+w[arm][:,1:]@x)
    assert np.isclose(x[0]-x[1],u['raw_gain'])
    wins,anchor=y[:,j]==3,y[:,0]==3
    resc=int(np.count_nonzero(wins&~anchor));harm=int(np.count_nonzero(anchor&~wins))
    obs.append((pred,x[0]-x[1],resc-harm,resc,harm))
   yes,no=[subset([r for r in obs if (r[0]>0)==b]) for b in [True,False]]
   raw_yes,raw_no=[subset([(r[1],r[0],*r[2:]) for r in obs if (r[1]>0)==b]) for b in [True,False]]
   delta=[(int(p>0)-int(v>0))*g/32 for p,v,g,*rest in obs]
   better=yes['actual']-raw_yes['actual']
   assert round(32*sum(delta))==better
   cal=no['n']>0 and no['actual']<=0 and better>=0
   assert method[arm]==('calibrated' if cal else 'raw')
   identity=np.zeros_like(w[arm]);identity[:,1]=1;identity[:,2]=-1
   assert np.array_equal(active[arm],w[arm] if cal else identity)
   ans[arm]=dict(selected=method[arm],heldout=len(obs),cal_accept=yes,cal_reject=no,raw_accept=raw_yes,raw_reject=raw_no,cal_minus_raw=better,paired=ci(delta))
 assert len(set(v['heldout'] for v in ans.values()))==1
 result=dict(source=source,arms=ans)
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
 save('trial.checked',dict(time=__import__('time').time(),files={k:sha(k) for k in ['trial.finish','trial.audit','fit.audit','active/method.json','active/post.npz']}))
 print('VERIFIED TRAINING SELECT',fit['menus'],sha('trial.audit'))
