from gather import *
def point_run(r):
 row=run(r,'r','transfer')
 pts=row['pts']
 j=next((i for i,p in enumerate(pts) if p['a']!=p['Q'][0]),0)
 row['pts']=pts[j:j+1]
 return row
def ab_run(r):
 return [run(r,name,'ab',arm) for name,arm in [('r','full'),('r','masked'),('s','full')]]
def replay(row,p):
 s=State(p['context'],[],row['name'])
 for j,b in enumerate(row['blocks']):
  s=State(context(row['root'],j,int(j>=4)),s.M,row['name'])
  for a,n,fail,paid,y,haz,t in b['ledger']:
   if t<=s.n:continue
   z=s.take(a,paid,t)
   if j==p['block'] and t==p['t']:
    assert a==p['a'] and np.array_equal(history(s.M,j),p['post'])
    return s
 raise ValueError('missing action')
def qualify(row):
 if not row['pts']:return
 p=row['pts'][0];q=p['Q']
 used={tuple(f[0]) for j,b in enumerate(row['blocks']) for f in b['ledger'] if j<p['block'] or (j==p['block'] and f[-1]<=p['t'])}
 p['free']=[j for j in p['free'] if q[j] not in used]
 if len(p['free'])<2:row['pts']=[];return
 assert all(q[k]!=p['a'] for k in p['free'])
def match(rows):
 groups={}
 for row in rows:
  qualify(row)
  if not row['pts']:continue
  p=row['pts'][0]
  a=p['post'][p['ix'],72:76]
  k=(*a[:3].tolist(),int((256*a[-1]-1)//64))
  groups.setdefault(k,[]).append(row)
 for g in groups.values():
  for j in range(0,len(g)-1,2):
   for src,dst in ((g[j],g[j+1]),(g[j+1],g[j])):
    p=src['pts'][0];z=dst['pts'][0]
    p['donor']=dst['root']
    m=p['post'].copy()
    m[p['ix'],76:166].reshape(5,18)[:,6:13]=z['post'][z['ix'],76:166].reshape(5,18)[:,6:13]
    p['mismatch']=m
def predict(row):
 if not row['pts']:return
 p=row['pts'][0];m=p['post'].copy();m[p['ix'],76:166]=0
 p['summary']=m
 p['pred']={}
 for view in ['pre','post','summary','mismatch']:
  if view not in p:continue
  for name in (['r','s'] if view in ('pre','post') else ['r']):
   w=load(name);logits=head(w,p[view],p['x'])
   logits[:,2]=prob(logits[:,2],w['temp'])
   p['pred'][view if name=='r' else 'ordinary_'+view]=logits[:,[2,9]]
def eval_a(row):
 if not row['pts']:return None
 p=row['pts'][0];s=replay(row,p)
 return future(s,p,30000,4)
def eval_b(rows):
 scores=[]
 for row in rows:
  root=row['root'];items=[]
  for j,b in enumerate(row['blocks']):
   c=context(root,j,int(j>=4))
   items.append([int(initial(c)[0].mode),*[roll(c,t,b['plan'])['y'][2] for t in range(901,905)]])
  scores.append(items)
 return scores
def parallel(fn,s):
 t=time.time();a=[]
 with ProcessPoolExecutor(12) as ex:
  for x in ex.map(fn,s):
   a.append(x)
   if len(a)%64==0:print(fn.__name__,len(a),round(time.time()-t),flush=True)
 return a
if __name__=='__main__':
 lock=read('lock.json')
 for f,v in lock['files'].items():assert sha(f)==v
 assert not Path('seal.json').exists()
 a=parallel(point_run,roots('transfer'))
 match(a)
 for row in a:predict(row)
 pack('a.plan',a)
 b=parallel(ab_run,roots('ab'))
 pack('b.plan',b)
 put('seal.json',dict(time=time.time(),files={f:sha(f) for f in ['lock.json','a.plan','b.plan']}))
 put('open.json',dict(time=time.time(),seal=sha('seal.json')))
 pack('a.grade',parallel(eval_a,a))
 pack('b.grade',parallel(eval_b,b))
 put('finish.json',dict(time=time.time(),files={f:sha(f) for f in ['open.json','a.grade','b.grade']}))
