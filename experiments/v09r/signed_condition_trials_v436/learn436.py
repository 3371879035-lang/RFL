from task436 import *
import torch, math
from torch import nn
torch.set_num_threads(2);torch.set_num_interop_threads(1)
K=12;BATCH=112;P5=np.array([(a,b) for a in range(5) for b in range(a+1,5)])
def loadall():
 a=[];ct=Counter()
 for row in rd(HOME/'history'/'done.json')['workers']:
  for h in (row['old'],row['fresh']):
   p=HOME/'history'/f"{h['kind']}_{h['i']}.npz";assert dig(p)==h['sha']
   with np.load(p) as v:a.append(dict(v));ct[h['kind']]+=len(v['id'])
 raw={k:np.concatenate([r[k] for r in a]) for k in a[0]};ids,ix=np.unique(raw['id'],return_index=True);data={k:v[ix] for k,v in raw.items()};fold=np.array([int.from_bytes(hashlib.blake2s(str(int(i)).encode(),digest_size=4).digest(),'little')%10 for i in ids]);return data,fold,ct
def distinct(s):
 # Each row holds the public pre-action state of five lower-policy trials. No outcome is consulted.
 on=s[:,:,1]>0;aa,bb=P5.T;nd=(s[:,aa]!=s[:,bb]).any(-1);return (on[:,aa].astype(int)+on[:,bb])*1+3*(on[:,aa]&on[:,bb]&nd)
def draw(data,ii,rng):
 b=len(ii);idx=np.arange(b);ts=np.argpartition(rng.random((b,24)),12,axis=1)[:,:13];ds=rng.integers(4,size=b);v=rng.integers(3,size=b)
 def pair(tt):
  ss=data['s'][ii[:,None],tt,ds[:,None]];p=(distinct(ss)+rng.random((b,10))*.5).argmax(1);a,b0=P5[p].T;return tt[idx,a],tt[idx,b0]
 t1,t2=pair(ts[:,:5]);t3,t4=pair(ts[:,5:10]);times=[t1,t2,t3,t4];st=np.array([data['s'][ii,t,ds] for t in times],'f4');zz=np.array([data['z'][ii,t,ds] for t in times],'i8');cv=data['c'][ii,ts[:,10],v].astype('i8');fc=data['c'][ii[:,None],ts[:,11:13]].astype('i8')
 return tuple(torch.from_numpy(x) for x in (data['x'][ii],ds,st,zz,v,cv,fc))
class Net(nn.Module):
 def __init__(self,mu,sd):
  super().__init__();self.register_buffer('mu',torch.tensor(mu));self.register_buffer('sd',torch.tensor(sd));self.fc=nn.Sequential(nn.Linear(len(mu),64),nn.Tanh(),nn.Linear(64,K));self.sh=nn.Linear(SIZ,32);self.emb=nn.Parameter(torch.randn(4,32)*.12);self.ly=nn.Linear(32,K*9);self.lm=nn.Linear(32,K*12)
  self.by=nn.Parameter(torch.randn(4,K,9)*.20);self.bm=nn.Parameter(torch.randn(4,K,12)*.22);self.link=nn.Parameter(torch.randn(4,9,12)*.09);self.ac=nn.Parameter(torch.randn(K,4,108)*.22);self.pc=nn.Parameter(torch.randn(K,3,9)*.26);self.register_buffer('oks',torch.tensor(hist_masks().reshape(4,-1)));self.register_buffer('okc',torch.tensor([False,True,True,True,True,True,True,True,False]));fm=np.ones((4,12),bool);fm[:,:3]=False;fm[2:,np.arange(12)%3!=1]=False;self.register_buffer('fm',torch.tensor(fm));self.register_buffer('direction',torch.tensor((1+np.sign(V[:,None]-V[None,:])).astype('i8')))
 def tables(self):
  return self.ac.masked_fill(~self.oks,-1e9).softmax(-1),self.pc.masked_fill(~self.okc,-1e9).softmax(-1)
 def local(self,s,d,z):
  I=torch.arange(len(d));h=torch.tanh(self.sh(s)+self.emb[d]);on=s[:,1:2]>0;ay=(self.ly(h).reshape(-1,K,9)+self.by[d]).masked_fill(~self.okc,-1e9).softmax(-1);y=z//12;m=z%12;am=(self.lm(h).reshape(-1,K,12)+self.bm[d]+self.link[d,y][:,None,:]).masked_fill(~self.fm[d,None,:],-1e9).softmax(-1);prob=ay[I,:,y]*am[I,:,m];neutral=torch.nn.functional.one_hot(torch.full_like(d,4),9)[:,None,:].float()
  return torch.where(on,prob,torch.ones_like(prob)),torch.where(on[:,:,None],ay,neutral),torch.where(on,ay[I,:,y],torch.ones_like(prob))
 def loss(self,b):
  x,d,s,z,v,c,fc=b;I=torch.arange(len(d));lp=lambda p:p.clamp_min(1e-24).log();norm=lambda p:p/p.sum(1,keepdim=True);w=self.fc((x-self.mu)/self.sd).softmax(1);A,C=self.tables();ra,y1,_=self.local(s[0],d,z[0]);rb,y2,_=self.local(s[1],d,z[1]);_,ya,py3=self.local(s[2],d,z[2]);_,yb,py4=self.local(s[3],d,z[3]);wa=norm(w*ra);wb=norm(wa*rb);lv=C[:,v,c].T;wv=norm(wb*lv);wc=norm(w*lv);target=self.direction[z[2]//12,z[3]//12];mat=(self.direction[None,:,:]==target[:,None,None]).float();pH=(ya*(yb@mat.transpose(1,2))).sum(2);truth=nn.functional.one_hot(fc,9).float().mean(1)
  def score(p):
   pr=(p@C.flatten(1)).reshape(-1,3,9);return -(truth*lp(pr)).sum(-1).mean()-.5*lp((p*pH).sum(1)).mean()-.25*(lp((p*py3).sum(1))+lp((p*py4).sum(1))).mean()
  return (score(w)+score(wb)+score(wv)+score(wc))/4-.2*(lp((w*ra).sum(1))+lp((wa*rb).sum(1))).mean()-.18*lp((w*A[:,d,z[0]].T).sum(1)).mean()-.15*lp((wb*lv).sum(1)).mean()
 def export(self,f):
  N=lambda t:t.detach().cpu().numpy();A,C=self.tables();a=dict(A=N(A),C=N(C),mu=N(self.mu),sd=N(self.sd),emb=N(self.emb),by=N(self.by),bm=N(self.bm),link=N(self.link))
  for k,l in [('f0',self.fc[0]),('f1',self.fc[2]),('sh',self.sh),('ly',self.ly),('lm',self.lm)]:a[k]=N(l.weight).T;a[k+'b']=N(l.bias)
  np.savez_compressed(f,**a)
def main():
 while not (HOME/'history'/'done.json').is_file():time.sleep(3)
 data,fold,counts=loadall();tr=np.flatnonzero(fold>=3);dv=np.flatnonzero(fold==2);ca=np.flatnonzero(fold<=1);n=len(tr);x=data['x'][tr];o=HOME/'fit';o.mkdir();np.savez_compressed(o/'split.npz',train=data['id'][tr],dev=data['id'][dv],cal=data['id'][ca]);wr(o/'start.json',dict(train=n,dev=len(dv),cal=len(ca),roots=len(fold),records=counts,ties=int(data['tie'].sum()),train_ties=int(data['tie'][tr].sum()),code=dig(Path(__file__)),protocol=dig(HOME/'PROTOCOL.md'),history=dig(HOME/'history'/'done.json')));rg=np.random.default_rng(436001);fixed=[draw(data,rg.choice(dv,BATCH),rg) for _ in range(24)];mu=x.mean(0);sd=np.maximum(x.std(0),.15);rows=[];selected=[];wall=time.monotonic()
 for rep,seed in enumerate((436117,436219)):
  torch.manual_seed(seed);rg=np.random.default_rng(seed);m=Net(mu,sd);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001);num=0;active=0;rr=[]
  def dev():
   with torch.no_grad():return float(np.mean([m.loss(z).item() for z in fixed]))
  init=dev()
  for ep in range(1,257):
   t=time.monotonic();ix=rg.permutation(tr)
   for i0 in range(0,n,BATCH):
    loss=m.loss(draw(data,ix[i0:i0+BATCH],rg));opt.zero_grad(set_to_none=True);loss.backward();opt.step();num+=1
   active+=time.monotonic()-t
   if ep in (8,32,96,256):
    f=o/f'model_{rep}_{ep}.npz';m.export(f);v=dict(rep=rep,epoch=ep,dev=dev(),initial=init,steps=num,active_seconds=active,file=f.name,sha=dig(f));wr(o/f'check_{rep}_{ep}.json',v);rr.append(v);print(v,flush=True)
  rows+=rr;selected.append(min(rr,key=lambda a:a['dev']))
 wr(o/'done.json',dict(complete=True,selected=selected,rows=rows,params=sum(z.numel() for z in m.parameters()),wall=time.monotonic()-wall,active_seconds=sum(a['active_seconds'] for a in rows if a['epoch']==256),steps=sum(a['steps'] for a in rows if a['epoch']==256)))
if __name__=='__main__':main()

