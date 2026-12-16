"""Extra Stage-0 checks. Only ledgers and numerics; no imports of the experiment."""
from collections import Counter
import numpy as np

def audit_cf(records,exposures,digest,check_value,paired):
 counts=Counter();pieces=[];vectors=[]
 for blocks,cf in zip(records,exposures):
  got={};n=0;effect=0
  for j,b in blocks:
   eligible=[l for l in b['log'] if l.get('decision') and l['k']=='deploy' and l['decision']['value'][2]<=0]
   paid=[l for l in b['log'] if l['k']=='probe']
   rows=[u for u in cf if u['e']==j];n+=len(rows)
   assert len(paid)==sum(u['paid'] for u in rows)
   assert bool(eligible)==sum(1-u['paid'] for u in rows)
   for u in rows:
    l,= [l for l in (paid if u['paid'] else eligible) if l['t']==u['t']]
    if not u['paid']:assert len(eligible)==u['eligible']
    assert digest([k for k in b['log'] if k['t']<l['t']])==u['pre']
    assert u['x']==l['decision']['x'] and l['decision']['value']==u['value']
    assert u['trace'][u['paid']]==[[k['n'],k['y'][2] if k['y'] else None] for k in b['log'] if k['t']>=l['t']]
    assert u['left']==l['left'] and len(u['trace'])==5 and len({tuple(t[0]) for t in u['trace'][1:]})==1
    for k,t in zip(('now','ask','masked','restore','keep'),u['trace']):
     assert sum(a for a,b0 in t)==u['left'] and sum(b0==0 for a,b0 in t)==u[k]
    p=check_value(u);assert u['paid']==(p>0)
    y=u['now']-u['ask']
    got.setdefault(int(u['paid']),[]).append([p,y,u['now']-u['restore'],u['restore']-u['masked'],u['masked']-u['ask'],u['now']-u['keep'],u['keep']-u['ask']])
  assert n==len(cf)
  vectors.append(got)
 stats={}
 for group,name in enumerate(('unbought','bought')):
  samples=[np.asarray(v.get(group,[])).reshape(-1,7) for v in vectors]
  x=np.vstack(samples);a,b=x[:,:2].T
  net=paired([(s[:,1].sum(),len(s)) for s in samples],24)
  if not len(a):stats[name]=dict(n=0,net=net);continue
  assert np.array_equal(b,x[:,2:5].sum(1)) and np.array_equal(b,x[:,5:].sum(1))
  stats[name]=dict(n=len(a),net=net,predicted=a.sum(),mse=np.mean((a-b)**2),zero=np.mean(b*b),
   slope=np.polyfit(a,b,1)[0] if np.ptp(a)>1e-9 else None,components=x[:,2:].sum(0).tolist(),
   read=paired([(s[:,4].sum(),len(s)) for s in samples],24),positive=int((b>0).sum()),negative=int((b<0).sum()))
 return stats

def factorial(data,grades,books,ledger,mean_ci,cf):
 rows=[];arms=('00','10','01','11');logs={key:[] for key in arms}
 for z,g in zip(data,grades):
  history=books[z['r']].copy();values=[]
  for key in arms:logs[key].append([])
  for j,(a,b) in enumerate(z['br'][2:]):
   d,i=z['factor'][j];s=z['soft'][j];scene=g['br'][j+2]
   assert d['ask_mask']=='empty' and i['ask_mask']=='prior'
   ledger(d,1536,book=history);ledger(i,1536)
   block=[]
   for k,u in zip(arms,(b,d,i,s)):
    assert u['src']==a['src'] and u['opts'][u['old']]==a['opts'][a['old']]
    assert not u['commit'] and not u['frozen'] and not any(l['k'] in ('review','verify') for l in u['log'])
    if j<5:logs[k][-1].append((j+2,u))
    end=scene['qs'].index(u['opts'][u['held']])
    block.append([sum(l['y'] is not None and not l['y'][2] for l in u['log']),sum(t[end][2] for t in scene['panels'][2]),
       sum(l['n'] for l in u['log'] if l['k']=='probe'),sum(l['k']=='probe' for l in u['log'])])
   values.append(block)
  rows.append(values)
 X=np.array(rows);U=X[:,:5].sum(1);signed=U*np.array([-1,1,-1,-1]);a,d,i,s=signed.transpose(1,0,2)
 labels=['failure_saving','extra_third_wins','probe_step_saving','probe_count_saving']
 ans=dict(arms=arms,fields=['fail','third_wins','probe_steps','probe_count'],stable=U.sum(0).tolist(),change=X[:,5].sum(0).tolist(),post_entry=X[:,1:5].sum((0,1)).tolist())
 for name,contrast in [('deploy',((d-a)+(s-i))/2),('investigate',((i-a)+(s-d))/2),('interaction',s-d-i+a),('joint',s-a)]:
  ans[name]={label:mean_ci(v,16) for label,v in zip(labels,contrast.T)}
 ans['forks']={k:cf(logs[k],[g['factor_cf'][k] for g in grades]) for k in arms}
 return ans

def outcome(f,d,t,n,y):
 return 0 if f<0 or f>=d else 1 if t<0 and (y or n>d+8) else 2 if t>d else 3
def delayfit(data,head,ids):
 assert [u['r'] for u in data]==ids
 x=[];y=[];fold=[]
 for j,a in enumerate(data):
  for role,q,row,cases in a['rows']:
   assert len(cases)==6 and q[9]>=0
   for c in cases:assert outcome(*c[:-1])==c[-1]
   x.append(row);fold.append(j<384);y.append(np.bincount([u[-1] for u in cases],minlength=4))
 X,Y,tr=map(np.asarray,(x,y,fold));W=np.asarray(head['coef'])
 P=np.exp(X@W.T);P/=P.sum(1)[:,None]
 residual=(6*P[tr]-Y[tr]).T@X[tr]+16*W
 assert abs(residual).max()<.05
 a=Y[tr].sum(0);v=Y[~tr];u=P[~tr]
 assert a.tolist()==head['counts'] and v.sum(0).tolist()==head['validation']
 vals=(v[:,:,None]*(u[:,None,:]-np.eye(4))**2).sum((0,1))/v.sum()
 ref=(v[:,:,None]*(a/a.sum()-np.eye(4))**2).sum((0,1))/v.sum()
 assert np.allclose([vals.sum(),ref.sum()],[head['brier'],head['reference']])
 return dict(training=a.tolist(),held=v.sum(0).tolist(),brier=vals.sum(),reference=ref.sum(),per_event=vals.tolist(),reference_event=ref.tolist(),steps=sum(k['steps'] for k in data))
def diagnostic(blocks):
 hist=Counter();cases=[]
 for r,lines in blocks:
  for ix,(l,n,y,after) in enumerate(lines):
   ev=l.get('diagnostic')
   if not ev or ev.get('post_code') is None:continue
   v=outcome(ev['first'],ev['deadline'],ev['class_at'],n,y)
   assert v==ev['post_code'] and np.isclose(sum(ev['forecast']),1)
   hist[['unidentified','clear','delay','persistent_or_short'][v]]+=1
   if ev['back']:
    k,limit,t,p=ev['back'];assert v==2 and 0<=t<limit==ev['first'] and not y
    hist['proposed']+=1;hist['next_selected']+=int(after==k)
   if v==2:cases.append([r,ix,ev['first'],ev['deadline'],ev['class_at'],ev['back'],after])
 return dict(counts=dict(hist),delayed=cases)
