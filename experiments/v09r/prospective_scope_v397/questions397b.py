from experiment397c import *
from concurrent.futures import ProcessPoolExecutor
NP=np.arange(4)
UABS=np.array([[[[uof(b,c^f,g) for f in range(4)] for c in range(4)] for b in range(4)] for g in range(4)],'f').transpose(0,2,1,3)
def menus(d):
 m={}
 with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
  for l in f:
   if l.startswith('["receipt_menu",'):
    _,k,h,u,r=json.loads(l);m[k,h,u]=r
 return m
def row(x,b,u,g,r,c,bb,ends,ok):
 o=observed(r['o4'],r['o5'],r['did']) if r['o5'] is not None else np.zeros(15,'f');return dict(x=np.r_[x,one(b),one(u)].astype('f'),o=o,live=r['o5'] is not None,nat=r['nat'],resp=r['resp'],g=int(g),c=int(c),bb=int(bb),ends=dict(ends),ok=bool(ok))
def merge_row(db,key,v):
 if key not in db:db[key]=v;return
 q=db[key];assert q['c']==v['c'] and q['g']==v['g'] and np.array_equal(q['x'],v['x']) and np.array_equal(q['o'],v['o']);assert q['bb']==v['bb'] or min(q['bb'],v['bb'])<0
 for a,y in v['ends'].items():
  if a in q['ends']:assert q['ends'][a]==y
  q['ends'][a]=y
 q['ok']|=v['ok'];q['bb']=max(q['bb'],v['bb'])
def branch(db,k,z,b,h,e,r,bit,B,actions,ok):
 ends=dict(actions);ends[5]=bit
 if r['nat']>=0:ends[r['nat']]=bit
 v=row(z['x'][h],b[h],e,z['g'][h],r,bit,B,ends,ok);merge_row(db,(int(z['ids'][h]),int(e)),v)
def physical_branch(db,z,b,h,e,old,rr,bb,default,commands,ok):
 ends={x:int(y) for x,y in commands.items()}
 if old>=0 and 4 in ends:ends[old]=ends[4]
 branch(db,None,z,b,h,e,rr,default,bb,ends,ok)
def archive(i,k,C):
 db={};n0=C['old_late_training'];n1=C['A_training']
 for j in range(*n0):
  d=PRE/'run1'/str(i)/f'{j:03}_practice';f=d/'factual_answers.json'
  if not f.is_file():continue
  A=js(f);Z=arr(d/(k+'_issued.npz'));native=js(d/'paired_questions_before_tests.json')['tickets'][k]
  for role in ['ordinary','condition']:
   for t,s in zip(A[k+'/'+role],native[role]):
    a=t['a']
    for h,(_,_,_,w) in zip(t['h'],t['paths']):
     bb=w//16;cn=w//4%4;y=w%4;u=int(Z['u'][h]);n=int(Z['nom'][h]);r=int(Z['roots'][h]);q=dict(x=np.r_[Z['x'][h,:-4],one(u),one(u)].astype('f'),o=Z['o'][h],live=True,nat=n,resp=-9,g=int(Z['g'][h]),c=cn,bb=bb,ends={a:y,5:cn,n:cn},ok=role=='ordinary' or s['why']=='schedule');merge_row(db,(r,u),q)
 mid=len(db)
 for j in range(*n1):
  d=ROOT/'run1'/str(i)/f'{j:03}_practice';f=d/'witness_actual_and_update.json'
  if not f.is_file():continue
  Z=arr(d/'public_before.npz');z=pubz(Z,k);b=arr(d/(k+'_before.npz'))['b'];ms=menus(d);sd=js(d/'ordinary.json')['default'][k];A=js(d/'source_actual_facts.json')[k];W=js(f)['receipts'][k];ask=js(d/'sources_before_intervention.json')[k]
  for t in sd:
   h=t['h'];e=int(b[h]);r=ms[k,h,e];branch(db,k,z,b,h,e,r,t['bit'],-1,{},True)
  for role in ['inquire','practice']:
   for loc,ss in [('source',A[role]),('witness',[t['actual'] for t in W[role]])]:
    for t,tk in zip(ss,ask[role]):
     h=t['h'];ok=(loc=='witness' or tk['why']=='scheduled')
     for e,cn,zr in [(t['b'],t['c'],t['L']),(t['v'],t['N'],t['R'])]:
      r=ms[k,h,e];physical_branch(db,z,b,h,e,r['resp'],r,t['B'],cn,{4:zr},ok)
 return db,mid
class Model(nn.Module):
 def __init__(self,n):
  super().__init__();self.shared=nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,56),nn.SiLU());self.c=nn.Linear(56,4);self.br=nn.Linear(56,16);self.y=nn.Linear(56,6*16*4)
 def forward(self,x):
  f=self.shared(x);return self.c(f),self.br(f).reshape(-1,4,4),self.y(f).reshape(-1,6,4,4,4)
class Later:
 def __init__(self,db,seed):
  self.data=db;rows=list(db.values());xx=np.array([r['x'] for r in rows]);oo=np.array([r['o'] for r in rows]);self.mu=xx.mean(0);self.sd=xx.std(0)+.2;self.ou=oo.mean(0);self.os=oo.std(0)+.2;self.rng=np.random.default_rng(seed);torch.manual_seed(seed);self.mod=Model(xx.shape[1]+16);self.opt=torch.optim.AdamW(self.mod.parameters(),lr=.0025,weight_decay=.002)
 def train(self,epochs):
  ls=[];rs=list(self.data.values());n=len(rs);xx=tensor((np.array([r['x'] for r in rs])-self.mu)/self.sd);oo=tensor((np.array([r['o'] for r in rs])-self.ou)/self.os);c=np.array([r['c'] for r in rs],int);br=np.array([r['bb'] for r in rs],int);ok=np.array([r['ok'] for r in rs]);live=np.array([r['live'] for r in rs]);mask=np.full((n,6),-1,int);ct=np.ones((6,4,4,4))*.35
  for i,r in enumerate(rs):
   for j,b in r['ends'].items():
    mask[i,j]=b
    if br[i]>=0:ct[j,c[i],br[i],b^c[i]]+=1
  # Same branch, however many programs sampled, supplies exactly one default label per pass.
  self.pr=np.log(ct/ct.sum(-1,keepdims=True)).astype('f');pr=tensor(self.pr);ixc=np.flatnonzero(ok);ixy=np.flatnonzero((br>=0)&live)
  for ep in range(epochs):
   iy=self.rng.choice(ixy,72);ic=self.rng.choice(ixc,48);ids=np.r_[iy,ic];market=live[ids]&(self.rng.random(len(ids))<.56);m=tensor(market[:,None]);x=torch.cat([xx[ids],oo[ids]*m,m],1);pc,bp,yp=self.mod(x);rng=self.rng.random((len(iy),6));avail=mask[iy]>=0
   # A factual identity may still be learned from ordinary paths, but does not displace informative physical alternatives where we measured them.
   non=avail.copy();non[:,5]=False
   for t,i0 in enumerate(iy):
    if rs[i0]['nat']>=0:non[t,rs[i0]['nat']]=False
   avail=np.where(non.any(1)[:,None],non,avail);a=np.argmax(np.where(avail,rng,-1),1);I=torch.arange(len(iy));A=tint(a);C=tint(c[iy]);B0=tint(br[iy]);Y=tint(mask[iy,a]^c[iy]);loss=F.cross_entropy(pc[len(iy):],tint(c[ic]))+F.cross_entropy(bp[I,C],B0)+F.cross_entropy(yp[I,A,C,B0]+pr[A,C,B0],Y);self.opt.zero_grad();loss.backward();self.opt.step();ls.append(loss.item())
  return dict(branches=n,ordinary=len(ixc),paid=len(ixy),loss=float(np.mean(ls)))
 def predict(self,x,b,e,g,obs=None):
  xx=np.concatenate([x,one(b),one(e)],1);n=len(x);oo=np.zeros((n,15),np.float32);mk=np.zeros((n,1),'f')
  if obs is not None:
   for h,r in enumerate(obs):
    if r['o5'] is not None:oo[h]=(observed(r['o4'],r['o5'],r['did'])-self.ou)/self.os;mk[h]=1
  with torch.no_grad():cp,rp,y=self.mod(tensor(np.c_[(xx-self.mu)/self.sd,oo,mk]));p=probs(cp);br=probs(rp);yy=probs(y+tensor(self.pr));yy[:,5]=0;yy[:,5,:,:,0]=1
  # The default request, or an old response already identified as literally the same request, is the same intervention.
  if obs is not None:
   for h,r in enumerate(obs):
    if r['nat']<0:yy[h]=yy[h,5:6];continue
    yy[h,r['nat']]=yy[h,5]
    if r['resp']>=0:yy[h,4]=yy[h,r['resp']]
  t=(yy*UABS[g][:,None]).sum(-1);val=np.einsum('nc,ncb,njcb->nj',p,br,t,optimize=True)
  return dict(value=val,conditional=t,p=p,br=br)
def prior_all(m,z,b):
 return [m.predict(z['x'],b,np.full(len(b),e),z['g']) for e in range(4)]
def pre_score(pre,h,e,j):return float(pre[e]['value'][h,j])
def plan(e,a):return str(int(e))+':'+str(int(a))
def unpl(s):return tuple(map(int,s.split(':')))
class Pool:
 def __init__(self):self.xx=[];self.y=[];self.co=np.zeros(10)
 def feat(self,xs,xw,pm,e0,ps,pw,source_delta,r,hb,v,bb):
  return np.array([1,pm,e0,ps,pw,source_delta,1/(1+np.mean(np.abs((xs-xw)/5))),float(r==4),float(r<4),float(v!=bb)],float)
 def fit(self):
  if self.xx:
   X=np.array(self.xx);self.co=np.linalg.solve(X.T@X+5*np.eye(X.shape[1]),X.T@self.y)
 def update(self,f,e,p,y):self.xx.append(f*e);self.y.append(y-p)
 def rate(self,f):return float(np.clip(f@self.co,-1,1))

