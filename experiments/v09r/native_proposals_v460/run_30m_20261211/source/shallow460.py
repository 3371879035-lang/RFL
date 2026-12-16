"""One new shallow potential over visible experience and native edit sequences; nothing pretrained."""
from native460 import *
import torch.nn.functional as tf
from functools import lru_cache
def T(x):return torch.as_tensor(x,dtype=torch.float32)
def I(x):return torch.as_tensor(x,dtype=torch.long)
class Reader(nn.Module):
    def __init__(self):
        super().__init__();k=48;d=16
        self.hist=nn.Linear(HD,k);self.prog=nn.Linear(2*AD,k,bias=False)
        self.base=nn.Linear(k,2);self.trial=nn.Linear(k,NZ);self.cost=nn.Linear(k,2);self.facts=nn.Linear(k,2*PD)
        self.qa=nn.Linear(k,d);self.aa=nn.Linear(k,d,bias=False);self.rc=nn.Embedding(NZ,d);self.scales=nn.Parameter(torch.zeros(3))
        nn.init.normal_(self.base.weight,std=.015);nn.init.constant_(self.base.bias,-3.8);nn.init.normal_(self.rc.weight,std=.015)
    def encode(self,h,x):return torch.tanh(self.hist(h)[:,None]+self.prog(x))
    def basev(self,f):
        y=self.base(f).sigmoid();return 2*(y[...,0]-y[...,1])
    def forward(self,h,x):
        f=self.encode(h,x);mom=self.base(f).sigmoid();v=2*(mom[...,0]-mom[...,1]);logits=self.trial(f);prob=logits.softmax(-1)
        rel=torch.tanh(self.qa(f)[:,:,None]+self.aa(f)[:,None]);adj=rel@self.rc.weight.T/4
        # Same paid observation is evidence once only. Under the pretrial forecast its correction is centred.
        adj=adj-(adj*prob[:,:,None]).sum(-1,keepdim=True)
        return dict(mom=mom,v=v,logits=logits,pz=prob,adj=adj,cost=self.cost(f).sigmoid(),facts=self.facts(f).unflatten(-1,(2,PD)),scales=2*self.scales.sigmoid())
    @torch.inference_mode()
    def propose(self,s):
        h=T(s.h[None]);x=T(s.x[None]);v=self.basev(self.encode(h,x))[0].numpy()
        ix=np.argsort(-v,kind='stable')[:3];return [s.pgs[i] for i in ix]
    @torch.inference_mode()
    def predict(self,s,sl):
        k=self(T(s.h[None]),T(np.stack([s.features(pg) for pg in sl])[None]))
        return {a:(v if a=='scales' else v[0]).numpy().copy() for a,v in k.items() if a in ('v','pz','adj','cost','scales')}
def train_batch(nets,opts,z,rngs,n=64):
    losses=[]
    for j,rng in enumerate(rngs):
        ix=rng.integers(len(z['h']),size=n);ii=np.arange(n);q=rng.integers(3,size=(n,3));v=z['probe'][ix];data=z['ph'][ix]
        yy=T((z['checks'][ix].sum(-1)>0)*z['future'][ix].mean(-1));ym=torch.stack((yy.clamp_min(0),(-yy).clamp_min(0)),-1)/2
        cq=T(z['qprice'][ix].mean(1)/42);cv=T(z['vprice'][ix]/168)
        for mi,mode in enumerate(MODES):
            k=2*j+mi;net=nets[k];f=net(T(z['h'][ix]),T(z['x'][ix]));fc=f['facts']
            # Each practice actually has a left and a right run. Supervise both equally in all models, across all three replicates.
            def hub(a,b):
                d=a-b;return tf.smooth_l1_loss(d,torch.zeros_like(d))
            # [n,rep,offer,2,30] -> average over replicates (compute mean of individual penalties)
            fact=hub(fc[:,None],T(data))
            if mode=='symmetric':extra=fact
            else:extra=hub((fc[:,:,1]-fc[:,:,0])[:,None],T(data[:,:,:,1]-data[:,:,:,0]))
            le=sum(tf.cross_entropy(f['logits'].flatten(0,1),I(v[:,t]).flatten()) for t in range(3))/3
            loss=tf.binary_cross_entropy(f['mom'],ym)+2*tf.mse_loss(f['v'],yy)+.12*(fact+extra)+.25*le
            loss=loss+.5*(tf.mse_loss(f['cost'][:,:,0],cq)+tf.mse_loss(f['cost'][:,:,1],cv))
            updates=0.
            for t in range(3):
                qq=q[:,t];ss=v[ii,t,qq];adj=f['adj'][I(ii),I(qq)].gather(2,I(ss)[:,None,None].expand(-1,3,1)).squeeze(2)
                updates=updates+adj;post=f['v']+f['scales'][t]*updates/(t+1)
                loss=loss+(tf.mse_loss(post,yy)+.35*tf.mse_loss(post[:,:,None]-post[:,None,:],yy[:,:,None]-yy[:,None,:]))/3
            op=opts[k];op.zero_grad();loss.backward();op.step();losses.append(float(loss.detach()))
    return losses
def saveck(f,nets,step):
    with f.open('xb') as out:torch.save(dict(states=[t.state_dict() for t in nets],steps=step,seeds=SEEDS,modes=MODES),out)
@lru_cache(maxsize=1)
def loadck(f):
    ck=torch.load(f,map_location='cpu',weights_only=True);out=[]
    for v in ck['states']:
        n=Reader();n.load_state_dict(v);out.append(n.eval())
    return out
def belief(s,hist):
    if not hist:return np.r_[0.,s['v']]
    return np.r_[0.,s['v']+s['scales'][len(hist)-1]*np.mean([s['adj'][q-1,:,z] for q,z in hist],axis=0)]
def best(v,current=0):
    ma=float(np.max(v));return int(current if float(v[current])>=ma-1e-9 else np.argmax(v))
def policy(s,cash,bgain):
    # F is always legal. The same formula and forecasting network serve both slates.
    cost=np.r_[0.,168*s['cost'][:,1]];base=belief(s,[])
    def offers(v,money):
        rank=v+bgain*((money-cost)>=168)
        return np.where((np.arange(4)==0)|(money>=168),rank,-1e10)
    dry=offers(base,cash);pr=[];g=[]
    for j in range(3):
        left=cash-42*float(s['cost'][j,0]);post=np.column_stack((np.zeros(NZ),s['v']+s['scales'][0]*s['adj'][j].T))
        vs=offers(post,left);pr.append(offers(base,left));g.append(float(s['pz'][j]@vs.max(1)-dry.max()))
    q=int(np.argmax(np.round(g,8)))+1;ordinary=int(np.argmax(base[1:]))+1
    return q,ordinary,bool(cash>=42 and g[q-1]>1e-7),np.array(g),best(dry)
def nominate(s,hist,cash,bgain):
    return best(np.where((np.arange(4)==0)|(cash>=168),belief(s,hist)+bgain*((cash-np.r_[0.,168*s['cost'][:,1]])>=168),-1e10))
