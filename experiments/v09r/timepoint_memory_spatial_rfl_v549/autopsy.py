"""Read-only decomposition, not used in the promotion rule."""
from audit549 import *
def stats(vals):
 v=np.array(vals,int);return dict(n=len(v),total=v.sum(),roots_positive=(v>0).sum(),roots_negative=(v<0).sum(),lo5=np.sort(v)[:5].tolist(),hi5=np.sort(v)[-5:].tolist())
def B(rows):
 alpha,beta=js('blend.json')
 data=[]
 for a,v in rows:
  if not v['Y']:continue
  y=np.array(v['Y']);p=a['p'];d=a['d'];j=a['j'];Q=a['Q']
  g=y.sum(1)-y[0].sum()
  direct=p[:,0]-p[0,0];excl=(d-beta*direct)/alpha
  # counterfactual discovery and confirmation exchange
  found=0
  for i in (0,1):
   winner=int(y[:,i::2].sum(1).argmax())
   found+=int((y[winner,1-i::2]-y[0,1-i::2]).sum())
  z=dict(value=d[j],actual=g[j],support=found,flip=int(sum(y[j]!=y[0])),rescues=(y[j]>y[0]).sum(),breaks=(y[j]<y[0]).sum(),
        type='rollback' if Q[j]==a['o'] else 'keep' if Q[j][:4]==Q[0][:4] else 'rebuild',base=int(y[0].sum()),pred=float(p[0,0]))
  for name,vv in [('direct',direct),('exclusive',excl)]:
   k=int(1+vv[1:].argmax())
   z[name]=g[k];z[name+'_same']=k==j;z[name+'_pos']=vv[j]>0
  data.append(z)
 def report(a):
  return dict(n=len(a),pred=24*sum(x['value'] for x in a),actual=stats([x['actual'] for x in a]),opportunity=stats([x['support'] for x in a]),
   rescued=sum(x['rescues'] for x in a),broken=sum(x['breaks'] for x in a),old=sum(x['base'] for x in a),old_pred=sum(x['pred']*24 for x in a),
   types={k:stats([x['actual'] for x in a if x['type']==k]) for k in ['rollback','keep','rebuild']},
   forced_direct=sum(x['direct'] for x in a),forced_exclusive=sum(x['exclusive'] for x in a),
   both_agree=stats([x['actual'] for x in a if x['direct_same'] and x['exclusive_same']]),
   oppose=stats([x['actual'] for x in a if not (x['direct_pos'] and x['exclusive_pos'])]))
 order=np.argsort([z['value'] for z in data],kind='stable')
 return dict(all=report(data),quartiles=[report([data[i] for i in ix]) for ix in np.array_split(order,4)])
def F(rows):
 data=[]
 for a,v in rows:
  if 'Y' not in v:continue
  u=a['one'];Q=u['D'];j,p,profit,inv,verified=u['views']['split'];old=a['old'];y=v['Y']
  best=max(Q,key=lambda t:sum(v['discover'][t]))
  g=lambda t:sum(y[t])-sum(y[old])
  data.append(dict(gap=g(best)-g(j),potential=g(best),nom=g(j),decision=g(p),action=j==p,prior=verified,
           blocked=verified and inv<=.5,sign=profit>0,old_failed=not u['first'][2],isnew=best not in u['C']))
 def report(ls):
  return dict(n=len(ls),opportunity=sum(z['potential'] for z in ls),nomination=sum(z['nom'] for z in ls),commit=sum(z['decision'] for z in ls),adopt=sum(z['action'] for z in ls),gap=stats([z['gap'] for z in ls]),best_new=sum(z['isnew'] for z in ls))
 return {k:report([z for z in data if func(z)]) for k,func in [('all',lambda z:True),('verified',lambda z:z['prior']),('not_verified',lambda z:not z['prior']),('adopted',lambda z:z['action']),('nonpositive',lambda z:not z['sign']),('positive_but_protected',lambda z:z['sign'] and z['blocked']),('first_captured',lambda z:z['old_failed']),('first_escaped',lambda z:not z['old_failed'])]}
if __name__=='__main__':
 locks()
 z={g:dict(hold=B(subset(load('hold',21,2048),g)),strict=F(subset(load('mem',20,512),g))) for g in groups}
 f=Path('autopsy.json')
 if f.exists():assert js(f)==json.loads(dump(z))
 else:f.open('x').write(dump(z))
 print('DIAGNOSTIC',sha(f))
