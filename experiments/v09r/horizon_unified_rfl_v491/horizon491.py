"""One policy-improvement step over a frozen continuation policy. Training slots only."""
from loop491 import *
import copy
from horizonfit491 import fit

def continuation(c,snap,i,salt,vis):
 st=copy.deepcopy(snap);s,L,j,_=st
 n=len(L);h=H-s['steps']
 a=policy(c,s['role'],s['m'],None,visits=vis,snap=st,forced=i,offset=salt,deploy_first=True)
 logs=a['log'][n:]
 assert logs[0]['k']=='deploy' and logs[0]['i']==i and sum(l['n'] for l in logs)==h
 # A separate paired tape checks final retained-policy escape, never enters the trajectory.
 recurrence=(logs[0].get('diagnostic') or {}).get('post_code')
 original=L[n-1].get('diagnostic')
 if original and original['post_code']==2 and original['back']:
  # Recheck the same mechanism and deadline, even for a different single operation.
  tr=observed(c,logs[0]['t']+salt,a['opts'][i],256)
  parent=s['parent'][L[n-1]['i']]
  recurrence=delay.label(divergence(tr,[a['opts'][parent]])[0][0],original['deadline'],
                        class_at(tr,original['typ']),tr['n'],tr['y'][2])
 out=roll(c,900000+salt,a['opts'][a['held']])
 return dict(trace=[[l['n'],l['y'][2] if l['y'] else None,l['k']] for l in logs],
             delay=recurrence,end=[out['n'],out['y'][2]])

def design(snap,d,ids,previous=False):
 s,L,j,frozen=snap;rt=d['routing'];i=L[-1]['i'] if previous else rt['ref']
 rows=[]
 for k,task,source in ids:
  assert i!=k
  x=routes.features(s,i,k,d['adj'],d['dur'],H-s['steps'],task,rt['base'])
  x=routes.inputs(s,i,k,task,x,H-s['steps'])
  rows.append([k,task,source,x])
 return i,rows
def experiment(c,snap,design0,rep,idx):
 s,L,j,frozen=snap;i,rows=design0
 ids=[i]+[a[0] for a in rows]
 offsets=[10000+idx*20000+t*2000 for t in range(rep)]
 out=[[continuation(c,snap,k,o,s['visits']) for o in offsets] for k in ids]
 return dict(e=c[1],t=j,pre=digest(L),left=H-s['steps'],visits=s['visits'],prior_probe=any(l['k']=='probe' for l in L),ids=ids,programs=[s['qs'][k] for k in ids],bids=rows,branches=out)
def normal(r):
 role=roles[(r//2)%2];m=blank();rows=[];cost=0;seen=set()
 rng=random.Random(seed(r,'readout'))
 for j in range(3):
  c=context(r,j,int(j==2 and r%3==0));vis=2-j
  def capture(snap,d):
   rt=d.get('routing')
   if not rt:return
   opts=[]
   for task in ('reuse','revise'):
    if task in seen:continue
    group=[a[:3] for a in rt['bids'] if a[1]==task]
    if group and (len(snap[1])>1 or j==2 or task=='reuse'):
     opts.append(rng.choice(group));seen.add(task)
   if opts:rows.append(experiment(c,snap,design(snap,d,opts),3,len(rows)))
  policy(c,role,m,None,visits=vis,observe=capture)
  cost+=H
  if len(seen)==2:break
 return dict(r=r,role=role,base=cost,rows=rows)
def branch(c,snap,i,salt):
 a=copy.deepcopy(snap);s=a[0]
 return policy(c,s['role'],s['m'],None,snap=a,visits=2,forced=i,offset=salt,draw=a[2]+1,deploy_first=True)
def special(r):
 # Deliberately obtain *real* shifted failures. Do not select by outcome on the label tapes.
 role=roles[(r//2)%2];c=context(r);u=policy(c,role,blank(),None,visits=2,draw=0)
 res=dict(r=r,role=role,base=0,rows=[],attempts=[])
 if not isinstance(u,tuple):res['base']=H;return res
 snap,d=u;s=snap[0];res['base']=s['steps']
 if s['v']['y'][2]:return res
 n=s['net'];priority=d['adj']+(1-d['adj'])*n['support']*n['repair']
 for aidx,i in enumerate(np.argsort(-priority[1:])[:3]+1):
  v=branch(c,snap,int(i),200000+aidx*2000)
  if not isinstance(v,tuple):res['base']+=H-s['steps'];continue
  (sa,L,j,fr),da=v;res['base']+=L[-1]['n']
  if not sa['deadlines']:continue
  # Explore diverse later branch points with room for an earlier alternative.
  pool=[k for k in sa['deadlines'] if sa['parent'][k]==i and 0<=sa['di'][k][0]<sa['deadlines'][k]]
  pool=sorted(pool,key=lambda k:-sa['prognosis'][k][2])
  for bidx,k in enumerate(pool[:10]):
   w=branch(c,v[0],k,300000+(aidx*10+bidx)*2000)
   if not isinstance(w,tuple):res['base']+=H-sa['steps'];continue
   (sb,z,turn,fr),db=w;log=z[-1];res['base']+=log['n']
   ev=log['diagnostic'];back=ev and ev['back']
   res['attempts'].append([int(i),k,ev['post_code'] if ev else None,log['y'][2]])
   if not back or not db['routing']:continue
   earlier=back[0]
   available=[b for b,q in enumerate(sb['qs']) if q[9]<0 and b!=k and db['risk'][b]<2]
   if not available:continue
   # Best independent single under the same base forecast before ties were collapsed.
   single=min(available,key=lambda b:float(rate(db['adj'][b],db['dur'][b])))
   ids=[(single,'revise','independent'),(earlier,'revise','upstream')]
   row=experiment(c,w[0],design(w[0],db,ids,True),6,0)
   row['evidence']=[log['y'][2],ev['post_code'],ev['first'],ev['deadline'],ev['class_at'],back[2]]
   res['rows'].append(row);return res
 return res
if __name__=='__main__':
 assert (D/'direct.json').exists() and not (D/'post.json').exists()
 with ProcessPoolExecutor(12) as pool:
  for part,fn in [('horizon',normal),('delayed',special)]:
   data=[]
   for z in pool.map(fn,roots(part)):
    data.append(z)
    if len(data)%128==0:print(part,len(data),sum(len(u['rows']) for u in data),time.ctime(),flush=True)
   put(part+'_data.json',data)
 model=fit()
 put('horizon.json',model)
