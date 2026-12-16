"""Root-disjoint reuse and revision experiments. No training branch is part of an evaluation budget."""
from loop490 import *
def sample(r):
 episodes=[]
 mem={role:blank() for role in roles[:2]}
 for j in range(3):
  c=context(r,j,int(j==2 and r%3==0));bank={};pairs=[]
  for role,m in mem.items():
   rec=[];u=policy(c,role,m,None,mode='heads',train_records=rec)
   assert sum(l['n'] for l in u['log'])==H
   group={}
   for task,src,i,q,x in rec:
    group.setdefault((task,src),[]).append((task,src,i,q,x))
   rng=random.Random(seed(r,j,role,'contrast'))
   for records in group.values():
    for task,src,i,q,x in rng.sample(records,min(3,len(records))):
     if i==q:raise ValueError()
     pairs.append([task,src,role,bank.setdefault(i,len(bank)),bank.setdefault(q,len(bank)),x])
  if any(l['y'] is None and l['left']>=256 for l in u['log']):raise ValueError()
  grades=[[[a['n'],a['y'][2]] for t in range(6) for a in [roll(c,1201+t,q)]] for q in bank]
  episodes.append(dict(roles=list(mem),actions=list(bank),grades=grades,pairs=pairs))
 return dict(r=r,episodes=episodes)
def fit(data,task):
 examples=[]
 for idx,z in enumerate(data):
  for u in z['episodes']:
   for key,src,role,i,j,x in u['pairs']:
    if key!=task:continue
    a,b=np.array(u['grades'])[[i,j],:,1]
    examples.append((x,float(np.mean(b>a)),float(np.mean(b<a)),idx))
 x,r,h,g=map(np.asarray,zip(*examples));y=np.c_[r,h]
 train=g<512;cal=(g>=512)&(g<640);test=g>=640
 # Ridge-probability contrasts are independently repriced on held roots.
 reg=np.diag([.5]+[8.]*(x.shape[1]-1))
 beta=np.linalg.solve(x[train].T@x[train]+reg,x[train].T@y[train]).T
 base=x@beta.T;C=[]
 for k in (0,1):
  a=np.c_[np.ones(cal.sum()),base[cal,k]]
  c=np.linalg.solve(a.T@a+np.diag([2.,.25]),a.T@y[cal,k]+[0,.25]);C.append(c.tolist())
 p=(np.array(C)[:,0]+base*np.array(C)[:,1]).clip(0,1)
 v=p[test,0]-p[test,1];target=r[test]-h[test]
 print(task,int(train.sum()),int(cal.sum()),int(test.sum()),float(np.mean((v-target)**2)),float(np.mean(target**2)),flush=True)
 return [beta.tolist(),C]
if __name__=='__main__':
 assert not (D/'values.json').exists()
 with ProcessPoolExecutor(11) as pool:
  data=[]
  for u in pool.map(sample,roots('values')):
   data.append(u)
   if len(data)%128==0:print(len(data),time.ctime(),flush=True)
 put('action_pairs.json',data)
 put('values.json',{task:fit(data,task) for task in ('reuse','revise')})
