from plant521 import *
def feat(v):
 s=np.array(v['state'],float)
 return np.r_[v['bit']&1,v['bit']>>1,len(s)/14,len(v['hits'])/14,s[0]/6,s.mean(0)/8,s[-1]/8,np.bincount(v['request'],minlength=4)/14]
def intake(r):
 hist=[]
 for z in range(3):
  h=play(task(r,0,1,z));a=play(task(r,0,2,z),A)
  hist.append((h,a))
 f=hist[0][0]['state'][0]
 assert all((h['state'][0],h['request'][0])==(f,hist[0][0]['request'][0]) for h,a in hist)
 return dict(root=r,history=hist,Q=menu(f),swap=hashlib.sha256(str(r).encode()).digest()[0]%2)
def score(arg):
 d,start=arg;r=d['root'];scores=[];budget=0
 for z in range(3):
  L=[]
  for t in range(start,start+16):
   s=task(r,0,t,z);ys=[play(s,q) for q in d['Q']]
   budget+=sum(len(v['state']) for v in ys);L.append([v['bit'] for v in ys])
  scores.append(L)
 return np.array(scores,'u1'),budget
def util(bit):return ((bit&1)+(bit>>1))/2
def learn(data,y):
 features=np.array([[[1,*feat(h),*feat(a)] for h,a in g['history']] for g in data])
 pred=[]
 for limit in [33,65]:
  X=features[:,:,:limit];out=np.zeros_like(y)
  for k in range(4):
   ix=np.arange(len(X))%4==k
   x=X[~ix].reshape(-1,limit);v=y[~ix].reshape(-1,16)
   w=np.linalg.solve(x.T@x+np.eye(limit),x.T@(v-v.mean(1,keepdims=True)))
   out[ix]=X[ix]@w
  pred.append(out)
 return np.array(pred)
def picks(y,flip):
 choices=[]
 for a,b in [(0,1),(0,2),(1,2)]:
  for j in range(16):
   for k in range(16):
    d=min(y[a,j]-y[a,k],y[b,k]-y[b,j])
    if d>=.0625:choices.append((d,a,b,j,k))
 if not choices:return None
 _,a,b,j,k=max(choices)
 # canonical sort independent of outcome, then random swap
 i,l=sorted((j,k))[::(-1 if flip else 1)]
 return (a,b,i,l)

def process(v):
 s=np.array(v["state"],float)
 a=np.array(v['submitted'][:-1]);x=s[:-1]
 h=s[1:,0]-(x[:,0]+2*a-3)
 mask=x[:,0]+2*a-3>0
 moving=mask&(a>0)&(x[:,4]>0)
 short=(a==3)&(x[:,3]>=3)&(x[:,6]>1)
 loss=short&(s[1:,5]>x[:,5]-3)
 b=(s[:,7].astype(int)&2)==0
 return np.r_[feat(v)[12:],(h*mask).sum()/(mask.sum()+1),((h>0)&moving).sum()/14,loss.sum()/14,b.sum()/14,s[:,0].max()/10]
def conditional(data,lab):
 allx=np.array([[[1,*feat(h),*process(h),*feat(a)[:4],*np.eye(4)[a["bit"]],*process(a)] for h,a in g["history"]] for g in data])
 out=[]
 for x in (allx[:,:,:-25],allx):
  pred=np.zeros_like(lab)
  for i in range(4):
   b=np.arange(len(x))%4==i
   u=x[~b].reshape(-1,x.shape[2]);l=lab[~b].reshape(-1,16)
   w=np.linalg.solve(u.T@u+np.eye(u.shape[1]),u.T@(l-l.mean(1,keepdims=True)))
   pred[b]=x[b]@w
  out.append(pred)
 return np.array(out)

if __name__=='__main__':
 check('lockE.json');m=read('roots.json')
 put('wire.json',[wire(r) for r in m['wire']])
 data=list(map(intake,m['E']));dump('E.inputs',data)
 vals=jobs(score,[(r,100) for r in data]);dump('E.discovery',vals)
 y=util(np.array([v[0] for v in vals])).mean(2)
 dump('E.plan',dict(pred=learn(data,y),proc=conditional(data,(np.stack([v[0] for v in vals])==3).mean(2)),pairs=[picks(v,r['swap']) for v,r in zip(y,data)]))
 seal('E.seal',['lockE.json','wire.json','E.inputs','E.discovery','E.plan'])
 put('E.open',dict(time=time.time(),seal=sha('E.seal')))
 dump('E.grade',jobs(score,[(r,200) for r in data]))
 seal('E.finish',['E.open','E.grade'])
