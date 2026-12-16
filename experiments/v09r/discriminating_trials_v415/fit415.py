from shared415 import *
from learner415 import Ranker,keep_masks,DU_LIST,torch
from actor415 import InquiryNet,pairchoice
import hashlib
DUT=np.asarray(DU_LIST);KEYS=('ctx','X','Q','N','S','Y','ids')
def chunks(path,names,split=None):
 z={k:[] for k in KEYS}
 for fn in names:
  with np.load(path/fn,allow_pickle=False) as d:
   choose=slice(None) if split is None else (np.isin(d['panel'],[5,11])==split)
   for k in KEYS:z[k].append(d[k][choose])
 return {k:np.concatenate(v) for k,v in z.items()}
def load_groups(wire):
 o=[]
 for key in ('data_old','data_new'):
  path=OLD/key;meta=read(path/'exit.json');assert meta['complete'] and all(sha(path/k)==s for k,s in meta['shards'].items())
  o.append(chunks(path,sorted(meta['shards'])))
 path=ROOT/('wire_practice' if wire else 'practice1');z=read(path/'audit.json');fn=sorted(z['shards']);assert z['complete'] and all(sha(path/k)==s for k,s in z['shards'].items())
 if wire:o.append(chunks(path,fn));V=chunks(path,fn)
 else:o.append(chunks(path,fn,False));V=chunks(path,fn,True)
 return o,V
class Archive:
 def __init__(self,d,norm):
  self.rt=d['ids'];self.n=len(self.rt);c,x=d['ctx'],d['X'];self.cm,self.cs,self.xm,self.xs=norm;self.count=d['N'].astype(int);self.z=d['S'];self.mu=(d['Y']@DUT).astype('float32')/4
  self.raw=torch.tensor(x,dtype=torch.float32);self.c=torch.from_numpy((c-self.cm)/self.cs);self.x=(self.raw-torch.from_numpy(self.xm))/torch.from_numpy(self.xs);self.q=d['Q'].astype(int)
  val=(np.arange(x.shape[1])[None,:]<self.count[:,None]);self.valid=torch.from_numpy(val);self.vmu=torch.from_numpy(self.mu)
  # Informative strata are allowed in historical practice ONLY; inverse weights restore the natural per-root objective.
  self.stratum=(np.any((self.mu!=0)&val,axis=1)&np.any((DUT[self.z]>0)&val[:,None,:],axis=(1,2)));self.si=np.flatnonzero(self.stratum);self.seen=np.zeros(self.n,bool)
 def batch(self,rg,bs,idx=None):
  train=idx is None
  if train:
   idx=rg.integers(self.n,size=bs)
   if len(self.si):
    mask=rg.random(bs)<.5;idx[mask]=rg.choice(self.si,size=int(mask.sum()));wt=1/(.5+.5*self.stratum[idx]*self.n/len(self.si))
   else:wt=np.ones(bs)
   self.seen[idx]=True
  else:idx=np.array(idx);bs=len(idx);wt=np.ones(bs)
  a=(rg.random(bs)*self.count[idx]).astype(int);nt=self.z.shape[1];t=rg.integers(nt,size=bs);t2=(t+rg.integers(1,nt,size=bs))%nt
  qo=self.q[idx];i=torch.from_numpy(idx);T=lambda x:torch.from_numpy(np.ascontiguousarray(x,dtype=np.int64));return (self.c[i],self.x[i],self.raw[i],T(qo[:,0]),T(qo[:,1]),T(a),T(self.z[idx,t,a]),T(DUT[self.z[idx,t2,:]]),self.vmu[i],self.valid[i],torch.as_tensor(wt,dtype=torch.float32))
def norm_est(z):
 cm=[];c2=[];xm=[];x2=[]
 for d in z:
  c=d['ctx'];x=d['X'];ok=np.arange(x.shape[1])[None,:]<d['N'][:,None];x=x[ok];cm.append(c.mean(0,dtype=np.float64));c2.append(np.mean(c*c,0,dtype=np.float64));xm.append(x.mean(0,dtype=np.float64));x2.append(np.mean(x*x,0,dtype=np.float64))
 def mix(L):return .2*L[0]+.4*L[1]+.4*L[2]
 c=mix(cm);x=mix(xm);return [u.astype(np.float32) for u in (c,np.sqrt(np.maximum(mix(c2)-c*c,.01)),x,np.sqrt(np.maximum(mix(x2)-x*x,.01)))]
def export(net,norm,path):
 Z=dict(zip(('cm','cs','xm','xs'),norm))
 for tag in ('enc','hid','receipt','pair','pred'):
  l=getattr(net,tag);Z[tag+'w']=l.weight.detach().numpy().T;Z[tag+'b']=l.bias.detach().numpy()
 Z['emb']=net.emb.weight.detach().numpy()
 with path.open('xb') as f:np.savez_compressed(f,**Z)
@torch.no_grad()
def validation(net,data):
 rg=np.random.default_rng(41505091);tot=np.zeros(5);count=0
 for rep in range(6):
  for lo in range(0,data.n,128):
   ix=np.arange(lo,min(lo+128,data.n));ba=data.batch(rg,0,ix);_,lv=net.losses(ba);tot+=len(ix)*lv.numpy();count+=len(ix)
 return (tot/count).tolist()
@torch.no_grad()
def compare(net,path,data):
 M=InquiryNet(path);c0=data.c[0].numpy()*data.cs+data.cm;m=data.count[0];x=data.raw[0,:m].numpy();q,qo=map(int,data.q[0]);p,v=M.values(c0,x,q,qo)
 C=data.c[:1];X=data.x[:1,:m];Q=torch.tensor([q]);O=torch.tensor([qo]);h=net.programs(C,X,Q,O);pa=net.receipt(h).softmax(-1)[0].numpy();tv=np.empty_like(v)
 for a in range(m):
  for o in range(16):
   _,_,yy=net.conditional(h,data.raw[:1,:m],Q,torch.tensor([a]),torch.tensor([o]),net.DU[O]);tv[a,:,o]=yy[0].numpy()
 err=max(float(abs(v-tv).max()),float(abs(p-pa).max()));assert err<1e-4,(err,q,qo)
 f=pairchoice(p,v);lit=max((sum(p[a,o]*max(v[a,b,o],v[a,k,o]) for o in range(16)),a,b,k) for a in range(m) for b in range(m) for k in range(b+1,m));assert abs(lit[0]-f['value'])<1e-5
 return err
def run(wire):
 out=ROOT/('wire_fit' if wire else 'fit1');out.mkdir();alltime=time.monotonic();torch.set_num_threads(5);torch.manual_seed(41510083);rg=np.random.default_rng(41503591)
 if not wire:assert read(ROOT/'wire_fit'/'exit.json')['complete']
 code={s:sha(ROOT/s) for s in ('MODEL.md','PROTOCOL.md','shared415.py','learner415.py','actor415.py','fit415.py')};dump(out/'start.json',dict(seconds=(4 if wire else 1800),sources=code,practice=sha(ROOT/('wire_practice' if wire else 'practice1')/'audit.json')))
 ds,V=load_groups(wire);norm=norm_est(ds);G=[Archive(z,norm) for z in ds];V=Archive(V,norm);del ds
 if not wire:assert all(set(V.rt).isdisjoint(g.rt) for g in G)
 net=Ranker(G[0].c.shape[-1],G[0].x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.00085,weight_decay=.006)
 steps=0;secs=0.;nxt=0;logs=[];used=Counter();cho=[.2,.4,.4];cuts=[(1 if wire else 300,'short'),(4 if wire else 1800,'long')];ck={};batches=Counter();tot=np.zeros(5);k=0
 while nxt<len(cuts):
  tick=time.monotonic();i=int(rg.choice(3,p=cho));bs=160;ba=G[i].batch(rg,bs);opt.param_groups[0]['lr']=.00018+.00067*.5*(1+np.cos(np.pi*min(secs/cuts[-1][0],1.)))
  loss,s=net.losses(ba);opt.zero_grad();loss.backward();opt.step()
  tot+=s.detach().numpy();k+=1;used[i]+=bs;batches[i]+=1;steps+=1;secs+=time.monotonic()-tick
  snap=secs>=cuts[nxt][0]
  if secs>=(len(logs)+1)*(1 if wire else 60) or snap:
   logs.append(dict(step=steps,active=secs,loss=(tot/k).tolist()));tot=np.zeros(5);k=0
   with (out/'progress.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(logs[-1])+'\n')
  if snap:
   tag=cuts[nxt][1];path=out/(tag+'.npz');export(net,norm,path);err=compare(net,path,V);val=validation(net,V);ck[tag]=dict(step=steps,active=secs,draws=dict(used),unique=[int(g.seen.sum()) for g in G],validation=val,torch_numpy_error=err,sha=sha(path));dump(out/(tag+'.json'),ck[tag]);print(tag,ck[tag],flush=True);nxt+=1
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-alltime,active=secs,steps=steps,parameters=sum(v.numel() for v in net.parameters()),sizes=[g.n for g in G],stratum=[len(g.si) for g in G],validation_roots=V.n,checkpoints=ck))
if __name__=='__main__':run(sys.argv[1]=='wire')

