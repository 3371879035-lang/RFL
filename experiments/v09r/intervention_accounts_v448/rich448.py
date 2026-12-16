from learner448 import *
from world448 import gzip,json,time,witness
from torch.nn.utils.rnn import pack_padded_sequence
WSEQ=44
def sequence(p,q):
 ctr={int(k):v for k,v in p['ctrl'].items()};l,r=P[q];T=max(len(ctr[l]['tr']),len(ctr[r]['tr']));z=np.zeros((T,WSEQ),'f4')
 for side,k in enumerate((l,r)):
  a=ctr[k];n=len(a['tr']);base=18*side
  if not n:continue
  z[:n,base]=1;z[:n,base+1:base+10]=np.asarray([t[0][:9] for t in a['tr']])/8.;z[np.arange(n),base+10+np.asarray(a['sub'],int)]=1;z[np.arange(n),base+14+np.asarray([t[2] for t in a['tr']],int)]=1
 z[:,36:]=z[:,20:28]-z[:,2:10];return z
def exfeat(x,q,c,s):
 return np.concatenate((x,np.eye(6,dtype='f4')[q],np.eye(J,dtype='f4')[c],np.eye(S,dtype='f4')[s]),axis=-1).astype('f4')
class Read(nn.Module):
 def __init__(self,n):
  super().__init__();self.gru=nn.GRU(WSEQ,32,batch_first=True);self.h=nn.Sequential(nn.Linear(n,64),nn.SiLU());self.tail=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,K))
  with torch.no_grad():self.tail[-1].weight.zero_();self.tail[-1].bias.zero_()
 def forward(self,x,seq,lens,logw):
  _,hid=self.gru(pack_padded_sequence(seq,lens.cpu(),enforce_sorted=False,batch_first=True));return (self.tail(torch.cat((self.h(x),hid[-1]),1))+logw).softmax(-1)
class Receiver:
 def __init__(self,name,net):
  o=ROOT/'readers';l=rd(o/'lock.json');self.sparse=name=='sparse';self.B=net.B;self.n=Read(len(self.B['mx'])+6+J+S);p=o/(name+'.pt');assert dig(p)==l['fits'][name]['sha'];self.n.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'));self.n.eval()
 @torch.inference_mode()
 def use(self,H,x,q,c,s,raw,wp):
  a=np.zeros((1,WSEQ),'f4') if self.sparse else sequence(raw,q);zz=exfeat((x-self.B['mx'])/self.B['sx'],q,c,s);v=self.n(tf(zz[None]),tf(a[None]),ti([len(a)]),tf(np.log(wp.clip(1e-20))[None]))[0].numpy().astype('f8');v/=v.sum();return v,priority(v@H['mu'],H['inc'])
def seqdata(ph):
 out=[]
 for z in rd(ROOT/ph/'done.json')['shards']:
  p=ROOT/ph/('raw_%d.jsonl.gz'%z['i']);assert dig(p)==z['raw']
  with np.load(ROOT/ph/('batch_%d.npz'%z['i'])) as v:rt=v['rt'];qs=v['q'];cs=v['c'];ss=v['s']
  n=0
  with gzip.open(p,'rb') as f:
   for line in f:
    if line.startswith(b'["case",'):_,src=json.loads(line)
    elif line.startswith(b'["purchase448",'):
     _,(b,q,raw)=json.loads(line);assert rt[n]==src['root'] and q==qs[n] and witness(raw,src['r'],src['g'],[q])[0,cs[n]]==ss[n];out.append(sequence(raw,q));n+=1
  assert n==len(rt)
 return out
def trainreaders():
 o=ROOT/'readers';o.mkdir();tt=time.time();wr(o/'start.json',dict(utc=tt,sources={n:dig(ROOT/n) for n in ('rich448.py','READER.md','round_b/lock.json','active_a/done.json','active_b/done.json')}))
 pn=Planner('round_b');B=pn.B;data=[load_data(ph,('rt','X','q','c','s','reserve','check','Y')) for ph in ('active_a','active_b')];d={k:np.concatenate([s[k] for s in data]) for k in data[0]};seq=seqdata('active_a')+seqdata('active_b');nn0=len(seq);le=ti([len(a) for a in seq]);seqx=np.zeros((nn0,int(le.max()),WSEQ),'f4')
 for i,a in enumerate(seq):seqx[i,:len(a)]=a
 sx=tf(seqx);sx0=tf(np.zeros((nn0,1,WSEQ),'f4'));le0=ti(np.ones(nn0));nx=(d['X']-B['mx'])/B['sx'];xx=tf(exfeat(nx,d['q'],d['c'],d['s']));w=[];mu=[];kernel=[];mat=np.array([relevant(q) for q in EDGE]);cols=mat[np.argmax(d['reserve'][:,None]==np.asarray(EDGE),1)]
 with torch.no_grad():
  for t in range(0,nn0,96):
   ix=np.arange(t,min(nn0,t+96));p,m,h,_,bt=pn.net.heads(tf(nx[ix]));q=d['q'][ix];ids=np.c_[q*J+d['c'][ix],d['reserve'][ix,None]*J+cols[ix]];L=pn.net.laws(h,ti(ids)).exp();ii=torch.arange(len(ix));like=L[ii,0,:,ti(d['s'][ix])].clamp_min(1e-12).log();wp=(p.clamp_min(1e-12).log()+bt[ii,ti(q),None]*like).log_softmax(-1);w.append(wp);mu.append(m);kernel.append(L[:,1:].reshape(len(ix),24,K,6,3).sum(-1))
 w=torch.cat(w);mu=torch.cat(mu);kernel=torch.cat(kernel);trg=np.take_along_axis(d['check'],cols[:,None,:],2)//3;hist=tf(np.stack([(trg==n).mean(1) for n in range(6)],-1));y=tf(d['Y'].mean(1));y=y-y.mean(1,keepdim=True);idx=np.where(fitroot(d['rt']))[0];vv=np.where(~fitroot(d['rt']))[0];u,iv,n=np.unique(d['rt'],return_inverse=True,return_counts=True);rw=tf(1/n[iv]);fits={}
 for name in ('sparse','rich'):
  torch.manual_seed(4486301);rng=np.random.default_rng(4486301);net=Read(xx.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002);se,ln=(sx,le) if name=='rich' else (sx0,le0);best=None;trace=[];steps=0
  def score(ids):
   wp=net(xx[ids],se[ids],ln[ids],w[ids]);pr=torch.einsum('bk,bjks->bjs',wp,kernel[ids]);truth=hist[ids];bs=((pr**2-2*pr*truth).sum(-1)+1).mean(1);ce=-(truth*pr.clamp_min(1e-12).log()).sum(-1).mean(1);mse=((torch.einsum('bk,bka->ba',wp,mu[ids])-y[ids])**2).mean(-1);v=bs+.25*ce+12*mse;return rw[ids]@v/rw[ids].sum()
  for ep in range(1,29):
   net.train();ii=rng.permutation(idx)
   for t in range(0,len(ii),128):
    loss=score(ii[t:t+128]);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.);opt.step();steps+=1
   if ep in (2,4,8,12,16,20,24,28):
    net.eval()
    with torch.no_grad():val=sum(float(score(vv[t:t+256]))*float(rw[vv[t:t+256]].sum()) for t in range(0,len(vv),256))/float(rw[vv].sum())
    trace.append([ep,val])
    if best is None or val<best[0]:best=(val,ep,{k:v.detach().clone() for k,v in net.state_dict().items()})
  file=o/(name+'.pt');torch.save(best[2],file);fits[name]=dict(best_epoch=best[1],updates=steps,parameters=sum(p.numel() for p in net.parameters()),sha=dig(file),trace=trace)
 wr(o/'lock.json',dict(utc=time.time(),seconds=time.time()-tt,n=nn0,fit_roots=len(set(d['rt'][idx])),valid_roots=len(set(d['rt'][vv])),fits=fits));print(enc({k:v['best_epoch'] for k,v in fits.items()}),flush=True)
if __name__=='__main__':trainreaders()

