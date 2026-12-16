"""A hypothesis predicts publicly checkable consequences; no cause IDs or shift labels are inputs."""
from world456 import *
import torch.nn.functional as F
L=np.array([q[0] for q in Q]);R=np.array([q[1] for q in Q])
def T(x):return torch.as_tensor(x,dtype=torch.float32)
def I(x):return torch.as_tensor(x,dtype=torch.long)
def zero_old(x):return torch.zeros_like(x)
class Net(nn.Module):
    def __init__(self):
        super().__init__();bl=W.prev.block
        self.h=bl(252,36);self.x=bl(135,24);self.obs=nn.Embedding(N,10)
        self.state=bl(2*36+24+36+20+1,64);self.item=bl(64+24+4,40)
        self.pair=bl(80,40);self.prior=nn.Linear(40,3)
        self.claim=nn.Embedding(3,12);self.receipt=nn.Sequential(nn.Linear(92,72),nn.SiLU(),nn.Linear(72,N))
        self.uncond=nn.Linear(40,N);self.base=nn.Linear(40,2);self.util=nn.Sequential(nn.Linear(92,64),nn.SiLU(),nn.Linear(64,2))
        self.cf=nn.Linear(40,1);self.qc=nn.Linear(40,1);self.b=nn.Linear(64,2)
        with torch.no_grad():
            for lin in [self.base,self.util[-1],self.b]:lin.weight.mul_(.12);lin.bias.fill_(-4.8)
    def encode(self,z):
        x=self.x(T(z['x']));obs=self.obs(I(z['obs'])).flatten(1)
        h=self.state(torch.cat((self.h(T(z['h'])),self.h(T(z['bh'])),self.x(T(z['bx'])),T(z['cue']),obs,T(z['prefix'])[:,None]/168),-1))
        n=len(x);xs=torch.cat((torch.zeros_like(x[:,:1]),x),1)
        a=self.item(torch.cat((h[:,None,:].expand(-1,4,-1),xs,torch.eye(4)[None].expand(n,-1,-1)),-1))
        pair=self.pair(torch.cat((a[:,L],a[:,R]),-1))
        return h,a,pair
    def all3(self,d,item,head):
        # Each rival must predict its receipt on the SAME question.
        n,k,_=item.shape
        return head(torch.cat((d[:,None,None,:].expand(n,3,k,-1),item[:,None].expand(n,3,k,-1),
            self.claim.weight[None,:,None,:].expand(n,3,k,-1)),-1))
def moments(y):return torch.stack((y.clamp_min(0),(-y).clamp_min(0)),-1)/2
def expval(y):return (2*(y[...,0].sigmoid()-y[...,1].sigmoid()))
def subset(z,ind):return {k:z[k][ind] for k in ['x','h','bh','bx','cue','obs','prefix']}
def learn(net,opt,z,ix,dr,qr,rep):
    n=len(ix);a0=torch.arange(n);h,it,pa=net.encode(subset(z,ix))
    gain=T(z['yb'][ix].mean(-1)*(z['vd'][ix].sum(-1)>0))
    bg=T(z['by'][ix].mean(-1)*(z['bv'][ix].sum(-1)>0))
    b=z['hb'][ix].sum(-1);truth=I(1+np.sign(b[:,R]-b[:,L]));d=I(dr);q=I(qr);c=truth[a0,d]
    zz=I(z['z'][ix,rep,qr]);s=net.all3(pa[a0,d],pa[a0,q,None],net.receipt)[a0,c,0]
    u=net.all3(pa[a0,d],it,net.util)[a0,c];cost=T(z['vfee'][ix].sum(-1)/168)
    l1=F.cross_entropy(net.prior(pa).reshape(-1,3),truth.flatten())
    l2=F.cross_entropy(s,zz);l3=F.cross_entropy(net.uncond(pa)[a0,q],zz)
    lv=F.binary_cross_entropy_with_logits(u[:,1:],moments(gain[:,1:]))+F.binary_cross_entropy_with_logits(net.base(it)[:,1:],moments(gain[:,1:]))
    lb=F.binary_cross_entropy_with_logits(net.b(h),moments(bg))
    lc=F.mse_loss(net.cf(it)[:,1:,0].sigmoid(),cost[:,1:])+F.mse_loss(net.qc(pa)[a0,q,0].sigmoid(),T(z['qfee'][ix,rep,qr]/42))
    loss=l1+l2+.45*l3+3*(lv+lb)+lc
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
    return [float(x.detach()) for x in (loss,l1,l2,l3,lv,lb,lc)]
@torch.inference_mode()
def forecasts(net,pub):
    z={k:np.array([v]) for k,v in pub.items()};h,it,pa=net.encode(z)
    d=pa[0];p0=net.prior(d).softmax(-1).numpy().astype(float)
    lik=net.all3(d,pa.expand(6,-1,-1),net.receipt).softmax(-1).numpy().astype(float) # d,c,q,z
    mix=(p0[:,:,None,None]*lik).sum(1);post=(p0[:,:,None,None]*lik/mix[:,None,:,:]).transpose(0,2,3,1)
    cu=expval(net.all3(d,it.expand(6,-1,-1),net.util)).numpy().astype(float);cu[:,:,0]=0
    base=expval(net.base(it))[0].numpy().astype(float);base[0]=0
    # Centring makes the no-information posteriors identical to the direct decision for EVERY rival.
    raw=base+np.einsum('dqzc,dca->dqza',post-p0[:,None,None,:],cu)
    ac=net.cf(it).sigmoid()[0,:,0].numpy()*168;ac[0]=0
    return dict(pr=p0,lik=lik,mix=mix,post=post,u=raw,base=base,ac=ac,
          qc=net.qc(pa).sigmoid()[0,:,0].numpy()*42,b=float(expval(net.b(h))[0]),
          marginal=net.uncond(pa)[0].softmax(-1).numpy())
def plan(pred,balance,allowed):
    P=pred;bu=P['b'];ac=P['ac'];qc=P['qc'];p0=P['pr'];pz=P['mix']
    def options(u,bal):
        v=u+(bal[...,None]-ac>=168)*bu
        return np.where((np.arange(4)==0)|(bal[...,None]>=168),v,-1.e8)
    dry=options(P['base'],np.array(float(balance)));direct=int(np.argmax(dry))
    cash=balance-qc;dv=options(P['base'],cash);unread=dv.argmax(-1)
    v=options(P['u'],cash[None,:,None]);dec=v.argmax(-1)
    # VOI is the expected improvement over taking a fixed post-payment action.
    # An extra practice can free no cash; executable A and B settlements use real receipts, not estimates.
    val=(pz*v.max(-1)).sum(-1);voi=val-dv.max(-1)[None,:]
    info=(pz[...,None]*P['post']*np.log(np.maximum(P['post'],1.e-30)/p0[:,None,None,:])).sum((2,3))
    rank=[(round(float(val[d,q]),8),float(info[d,q]),-q,-d,d,q) for d in range(6) for q in allowed]
    *_,d,q=max(rank)
    ask=balance>=42 and val[d,q]>dry[direct]+1.e-7
    return dict(d=d,q=q,ask=bool(ask),direct=direct,dec=dec[d,q],unread=int(unread[q]),voi=float(voi[d,q]),info=float(info[d,q]),
           vantage=float(val[d,q]-dry[direct]),info_matrix=info,val=val,dec_all=dec,unread_all=unread)
def save(f,net,n):
    with f.open('xb') as o:torch.save(dict(state=net.state_dict(),steps=n),o)
def loadnet(f):
    n=Net();n.load_state_dict(torch.load(f,map_location='cpu',weights_only=True)['state']);return n.eval()
