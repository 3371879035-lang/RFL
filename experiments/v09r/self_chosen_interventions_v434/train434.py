from history434 import *
import time,torch
from torch import nn
torch.set_num_threads(2);torch.set_num_interop_threads(1)
K=12;WIDTH=40
class Model(nn.Module):
 def __init__(self,mu,sd):
  super().__init__();D=BASE+2*ARM;self.s0=nn.Linear(D,WIDTH);self.x0=nn.Linear(len(mu)+WIDTH,72);self.x1=nn.Linear(72,K);self.ly=nn.Linear(WIDTH,K*NY);self.lm=nn.Linear(WIDTH,K*16);self.ym=nn.Parameter(torch.randn(K,NY,16)*.12);self.T=nn.Parameter(torch.randn(K,NY)*.22);self.H=nn.Parameter(torch.randn(K,4,3)*.18);self.register_buffer('mu',torch.tensor(mu));self.register_buffer('sd',torch.tensor(sd))
 def loss(self,b):
  x,s,j,y,m,f,h=map(torch.from_numpy,b);ix=torch.arange(len(x));sh=torch.tanh(self.s0(s));w=self.x1(torch.tanh(self.x0(torch.cat(((x-self.mu)/self.sd,sh.mean(1)),1)))).softmax(-1);a=sh[ix,j];ly=self.ly(a).view(-1,K,NY).softmax(-1);lm=(self.lm(a).view(-1,K,16)+self.ym[:,y,:].permute(1,0,2)).softmax(-1);wy=w*ly[ix,:,y];py=wy.sum(1);wy=wy/py[:,None];wn=wy*lm[ix,:,m];pm=wn.sum(1);wn=wn/pm[:,None];T=self.T.softmax(-1);H=self.H.softmax(-1).flatten(1)
  def proper(wt):
   fut=wt@T;sig=(wt@H).reshape(-1,4,3);return -torch.log(fut.gather(1,f)).mean()-torch.log(sig.gather(2,h[:,:,None])).mean()
  pred=(proper(w)+proper(wy)+proper(wn))/3;return pred-.4*(torch.log(py)+torch.log(pm)).mean(),pred
 def export(self,p):
  a=lambda v:v.detach().cpu().numpy();d={k:a(getattr(self,k)) for k in ('mu','sd','ym','T','H')}
  for k in ('s0','x0','x1','ly','lm'):
   l=getattr(self,k);d[k]=a(l.weight).T;d[k+'b']=a(l.bias)
  np.savez_compressed(p,**d)
def main():
 o=HERE/'fit';o.mkdir();d,sz=loadgroups('DRB');fold=np.array([FOLD(r) for r in d['ids']]);tr=Samples(d,fold!=0,434009);dv=Samples(d,fold==0,434078);batch=192;fixed=[dv.draw(batch) for _ in range(32)];x=tr.draw(12000)[0];mu=x.mean(0);sd=np.maximum(x.std(0),.15);np.savez_compressed(o/'ids.npz',train=tr.d['ids'],dev=dv.d['ids']);names=['PROTOCOL.md','MATH.md','public434.py','history434.py','build434.py','train434.py']
 write(o/'start.json',dict(budget='3x600 sec optimizer loop',seeds=[434101,434102,434103],batch=batch,archive_roots=sz,train=len(tr.d['ids']),dev=len(dv.d['ids']),eligible=[len(tr.ok),len(dv.ok)],dims=[K,NY],protocol={n:sha(HERE/n) for n in names},data=sha(HERE/'data'/'bound.json')))
 start=time.monotonic();reports=[];selected=[]
 for r,seed in enumerate([434101,434102,434103]):
  torch.manual_seed(seed);tr.r=np.random.default_rng(seed);model=Model(mu,sd);opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001);steps=0;active=0;rows=[]
  def val():
   with torch.no_grad():return float(np.mean([model.loss(v)[1].item() for v in fixed]))
  untrained=val()
  for lim in (60,180,600):
   t0=time.monotonic();remaining=lim-active
   while time.monotonic()-t0<remaining:
    loss,_=model.loss(tr.draw(batch));opt.zero_grad(set_to_none=True);loss.backward();opt.step();steps+=1
   active+=time.monotonic()-t0;f=o/f'net_{r}_{lim}.npz';model.export(f);row=dict(rep=r,seed=seed,active=active,limit=lim,steps=steps,blocks=batch*steps,dev=val(),initial=untrained,file=f.name,sha=sha(f));rows.append(row);write(o/f'ck_{r}_{lim}.json',row);print(row,flush=True)
  reports.extend(rows);selected.append(min(rows,key=lambda v:v['dev']))
 write(o/'done.json',dict(complete=True,rows=reports,selected=selected,active=sum(r['active'] for r in reports if r['limit']==600),steps=sum(r['steps'] for r in reports if r['limit']==600),wall=time.monotonic()-start,parameters=sum(p.numel() for p in model.parameters()),start=sha(o/'start.json')))
if __name__=='__main__':main()
