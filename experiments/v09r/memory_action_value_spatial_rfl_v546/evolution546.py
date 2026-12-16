"""Only read the already sealed records. No policy, simulator, or reranking on confirmation."""
from audit546 import *
from collections import Counter,defaultdict
def traincount(path):
 counts={a:Counter() for a in 'rsdx'}
 for f in sorted(path.glob('practice*.jsonl')):
  for line in f.open():
   r,a,b=json.loads(line);e=b[2][5];c=counts[a]
   c['verified']+=int(sum(v[-1][2] for v in e['checks'])>=3)
   c['validation_steps']+=sum(v[0] for v in e['checks'])
   c['checked']+=int(bool(e['screen']))
   c['continuations']+=sum(y[2][0][0]==x[1] for x,y in zip(b,b[1:]))
   c['nontrivial']+=sum(y[2][0][0]!=b[0][2][0][0] for y in b[1:])
   c['screen_tapes']+=8*len(e['screen'])
   c['bABC'[e['cls']]]+=1
   for h in (b[0],b[2]):
    c['menus']+=1
    c['alternate_base_on_menu']+=int(any(alt[:4]!=h[3][0][:4] for alt in h[3][1:]))
 for arm in 'rsdx':
  c=counts[arm]
  rootclasses=defaultdict(set);hit=defaultdict(set)
  for f in sorted(path.glob('screen*.gz')):
   for row in gz(f):
    t=row[arm]
    c['extra_roots']+=1;c['extra_validated']+=int(sum(t['checks'])>=3)
    for u in t['cases']:rootclasses[row['root']].add(u['cls'])
  for f in sorted(path.glob('extra?'+arm+'*.gz')):
   for row in gz(f):hit[row[0]].add(row[2])
  for key,z in [('screen',rootclasses),('chosen',hit)]:
   c[key+'_paired']=sum(1 in v and len(v)>1 for v in z.values())
   c[key+'_distinct']=len(z)
   for j,k in enumerate('ABC',1):
    c[key+'_'+k]=sum(j in v for v in z.values())
 for v in read(path/'terminal.json'):
  for k,n in zip('bABC',v['drawn']):counts[v['arm']]['draw_'+k]+=n
 dist={a:defaultdict(Counter) for a in counts}
 for f in sorted(path.glob('*.data.npz')):
  with np.load(f) as z:
   v=z['mask'][:,:,0].copy();v[:,0]=False
   for j,key in enumerate('bABC'):
    rows=z['cls']==j
    w=z['y'][v&rows[:,None],13:22].reshape(-1,3,3)
    d,c,u=w.sum((0,1))
    dist[f.name[1]][key].update(n=int(sum(rows)),tapes=int(len(w)*12),D=int(d),C=int(c),U=int(u))
 return dict(exposure=counts,targets=dist)
def evaluate(path):
 stats=defaultdict(lambda:defaultdict(list));groups=[]
 for row,grade in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  r=row['r'];parts=['all','familiar' if r%2 else 'held']
  q,v,Q,_,P=row['changed'];i=Q.index(q);j=row['changed_nom'];assert i in range(len(Q))
  E=np.sum(grade['evidence'],axis=2)
  old=min(E[:,0])>=4;failed=not v[2][2];expired=old and max(E[:,1])<=2
  op=grade['options'];screen=np.array([p['screen'] for p in op]).reshape(len(op),2,8).sum(2)
  good=np.flatnonzero((screen>screen[0]).all(1))
  key='other'
  if old and failed:
   if min(E[:,1])>=4:key='A'
   if expired:key='B' if len(good) else 'C'
  keys=[key]+(['strict'] if expired else [])
  marks=np.array([p['confirm'] for p in op]);first=np.array([p['discover'] for p in op])
  top=int(first.sum(1).argmax())
  names=dict(old=0,discovery=top,nomination=j,decision=i)
  rec=dict(root=r,group=key,strict=bool(expired),initial_fail=bool(failed),replicable=good.tolist(),**names)
  groups.append(rec)
  for k in keys:
   for part in parts:
    data=stats[part+'_'+k]
    def add(t,x):data[t].append(float(x))
    add('eligible',len(Q)>1)
    add('all_zero',not marks.any())
    add('screen_available',len(good)>0)
    add('n',len(Q))
    add('upper_biased',marks.sum(1).max()-marks[0].sum())
    add('rescue_present',any((marks.sum(1)>marks[0].sum())&(first.sum(1)>first[0].sum())))
    for name,idx in names.items():
     diff=marks[idx]-marks[0]
     add(name+'_gain',diff.sum());add(name+'_escape',marks[idx].sum())
     add(name+'_revise',idx!=0);add(name+'_base',Q[idx][:4]!=Q[0][:4])
     add(name+'_rescue',sum(diff>0));add(name+'_break',sum(diff<0))
     add(name+'_better',diff.sum()>0);add(name+'_worse',diff.sum()<0)
     add(name+'_D',sum(op[idx]['D']))
     if idx:
      pd,pc,pu=P[idx]
      add(name+'_predicted',16*pd*pc*(2*pu-1))
      add(name+'_pred_C',sum(op[idx]['D'])*pc)
      add(name+'_pred_U',sum(diff!=0)*pu)
    add('nomination_minus_discovery',sum(marks[j]-marks[top]))
    add('acceptance_minus_nomination',sum(marks[i]-marks[j]))
 return dict(metrics={k:{n:ci(x) for n,x in e.items()} for k,e in stats.items()},cases=groups)
if __name__=='__main__':
 result={}
 for name in ('dev','formal'):
  f=Path(name)
  if not f.exists():continue
  result[name]={**traincount(f),**evaluate(f)}
 with open('evolution.json','x') as o:json.dump(result,o,indent=1,allow_nan=False)
