"""Pure numerical cross-fold and summary checks: no simulator/controller."""
from audit509 import *
from verifyPost import winner
from verifyA import compare,verify_episode

def inspect_summary(p,g):
 weights={'internal':[],'external':[]};changed=internal=0;diff=[];win=np.zeros(2,int)
 for row,rec in zip(p,g,strict=True):
  a=row['review'];dm,dx=a['dm'],a['dx']
  assert not dm[:,42:234].any() and not dx[:,83:].any()
  for i,h in enumerate([row['H'],row['receipt']['Full']]):
   assert np.allclose(dm[i,38:42],[h['bit']&1,h['bit']>>1,len(h['hits'])/14,len(h['state'])/14])
  for k in weights:
   z=a[k][row['f']].astype(float)
   weights[k].append(float(np.mean(1/(1+np.exp(z[:,0]-z[:,1])))))
  S=rec['scores'];aa=S['SummaryPre'];b=S['Summary']
  changed+=int(aa['j']!=b['j']);internal+=int(S['Internal']['j']!=S['Pre']['j'])
  diff.append((b['top']-aa['top'])/24);win+=[aa['top'],b['top']]
 return dict(changed=changed,internal_changed=internal,gain=ci(diff),wins=win,**{k:ci(v) for k,v in weights.items()})

def verify_cross(m):
 from verifyT import select7
 assert check('cross.lock')<check('cross.seal')<=read('cross.open')['time']<check('cross.finish')
 assert read('cross.open')['seal']==sha('cross.seal')
 p=raw('cross.plan');z=raw('cross.grade');pred=raw('cross.oof')
 assert [r for r,h in p]==m['cross']
 out=read('retrieval.json');tab=read('coverage.json')['table']
 vals={}
 for (r,h),b in zip(p,z,strict=True):
  if not h:assert b is None;continue
  v=h['v'];ax=v['bit'];a=h['a']
  assert not h['o']['bit'] and ax in (1,2) and h['o']['executed']!=v['executed']
  verify_episode(h['o'],());verify_episode(v,a)
  for k in ('rcover','rtop','scover','stop'):
   sc=h['scores'][k[0]];pool=h['pool'];g=h['cells'][k]
   ix=select7(v,pool,sc,tab[str(ax)])[0] if k.endswith('cover') else np.argsort(-sc,kind='stable')[:7].tolist()
   assert ix==g['ix'] and g['q']==[a,()]+[q for i in ix for q in (pool[i][1:],pool[i])]
   y,n,w=b[k]
   assert y.shape==(32,16) and np.array_equal(w,(y[:,1:2]==0)&np.isin(y[:,:1],[1,2])&np.isin(y[:,2::2],[1,2])&(y[:,3::2]==3))
   for col in 'rs':
    d=g[col];j,x=winner(d['raw'],g['q'],ax)
    assert j==d['j'] and np.allclose(x,d['features'])
    cnt=int(w[:,j//2-1].sum()) if j>=3 and j%2 else 0
    vals.setdefault(k+col,[]).append((r%4,x,np.mean(y[:,j]==3)-np.mean(y[:,0]==3),cnt))
 for k,l in vals.items():
  fold,X,y,c=map(np.array,zip(*l));oof=np.zeros(len(c))
  for f in range(4):
   mask=fold!=f;mu=X[mask].mean(0);sd=X[mask].std(0);sd[sd==0]=1;Z=(X[mask]-mu)/sd
   coef=np.linalg.lstsq(np.vstack([Z,np.sqrt(.05*sum(mask))*np.eye(Z.shape[1])]),np.r_[y[mask]-y[mask].mean(),np.zeros(Z.shape[1])],rcond=None)[0]
   oof[~mask]=y[mask].mean()+(X[~mask]-mu)@ (coef/sd)
  assert np.allclose(oof,pred[k],atol=1e-7)
  take=pred[k]>0
  assert out['n']==len(y) and out['table'][k[:-1]][k[-1]]==dict(net=int(y[take].sum()*32),strict=int((c[take]>0).sum()),bands=int(c[take].sum()),accepted=int(take.sum()))
 viable=[mode for mode in ('top','cover') if out['table']['r'+mode]['r']['strict']>0]
 assert out['choice']==(max(viable,key=lambda k:out['table']['r'+k]['r']['net']) if viable else None)
 return out

def check_summary(m):
 chain('summary')
 p=raw('summary.plan');y=raw('summary.grade')
 assert [h['r'] for h in p]==m['sumcheck']
 return inspect_summary(p,[compare(h,v) for h,v in zip(p,y,strict=True)])

if __name__=='__main__':
 m=read('roots.json')
 if len(sys.argv)>1:result=check_summary(m)
 else:result=verify_cross(m)
 print(result);save('summary.audit' if len(sys.argv)>1 else 'cross.audit',result)
