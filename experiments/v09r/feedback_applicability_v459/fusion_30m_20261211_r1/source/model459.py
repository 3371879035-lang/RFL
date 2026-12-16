"""Forecast before acting; one observed paired contrast can reweight, not certify, two history-conditioned forecasts."""
from source459 import *
import torch.nn.functional as F
EL=m.I(m.L);ER=m.I(m.R)
def block(dout_in,width):
    return nn.Sequential(nn.Linear(dout_in,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
class Reader(nn.Module):
    def __init__(self):
        super().__init__();common=64+40+2
        self.route_old=block(common+2*D,48);self.route_now=block(common+D,48)
        self.weight=nn.Linear(96,2);self.importance=nn.Linear(96,D);self.temp=nn.Linear(96,1)
        self.forecast=nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,2*D))
        self.idea=block(48+40+2,36)
        self.pre=nn.Linear(36,2)
        self.trace=block(2*D+9,32);self.post=nn.Sequential(nn.Linear(36+32,40),nn.SiLU(),nn.Linear(40,2))
        nn.init.normal_(self.pre.weight,std=.015);nn.init.zeros_(self.pre.bias)
        nn.init.normal_(self.post[-1].weight,std=.015);nn.init.zeros_(self.post[-1].bias)
        self.register_buffer('scale',torch.ones(D))
    def before(self,x):
        h,it,pa,b,anchor,prefix,hist,now,q=x
        ii=torch.arange(len(q));common=torch.cat((h,pa[ii,q],b[:,None],prefix[:,None]/168.),-1)
        code=torch.stack((self.route_old(torch.cat((common,hist.flatten(1)),1)),self.route_now(torch.cat((common,now),1))),1)
        hh=code.flatten(1);pr=self.weight(hh).softmax(-1);importance=self.importance(hh).softmax(-1)
        tau=F.softplus(self.temp(hh))+.001
        forecast=self.forecast(code).view(-1,2,2,D);role=torch.stack((EL[q,None]==torch.arange(4),ER[q,None]==torch.arange(4)),-1)
        cat=torch.cat((code[:,:,None].expand(-1,-1,4,-1),it[:,None].expand(-1,2,-1,-1),role[:,None].expand(-1,2,-1,-1)),-1)
        idea=self.idea(cat);raw=self.pre(idea)+anchor[:,None];prior_mom=(pr[:,:,None,None]*raw.sigmoid()).sum(1)
        return dict(pr=pr,imp=importance,tau=tau,forecast=forecast,idea=idea,raw=raw,prior=prior_mom)
    def read(self,a,tr,sym):
        # One physical observation. Difference is not a second independent receipt.
        delta=tr[:,1]-tr[:,0];f=a['forecast'];fd=f[:,:,1]-f[:,:,0]
        err=((delta[:,None]-fd)/self.scale).square();mis=(err*a['imp'][:,None]).sum(-1)
        logpost=a['pr'].clamp_min(1e-12).log()-.5*a['tau']*mis
        post=logpost.softmax(-1);sign=(sym%5-2).float()[:,None]/2.
        token=torch.cat((F.one_hot(sym//5,8).float(),sign),-1)
        e=self.trace(torch.cat((tr.flatten(1),token),-1))
        raw=a['raw']+self.post(torch.cat((a['idea'],e[:,None,None].expand(-1,2,4,-1)),-1))
        moments=raw.sigmoid()
        return dict(post=post,read=(post[:,:,None,None]*moments).sum(1),locked=(a['pr'][:,:,None,None]*moments).sum(1),mis=mis)
def values(mm):
    y=4*(mm[...,0]-mm[...,1]);return torch.cat((torch.zeros_like(y[...,:1]),y[...,1:]),-1)
def anchors(it):
    with torch.no_grad():
        off=old.readers()[0].base(it);return torch.logit(.5*off.sigmoid(),eps=1e-8).detach()
def feat(comp,prefix,history,current,q):
    h,it,pa,b,_=comp;it=m.T(it)
    return (m.T(h),it,m.T(pa),m.T(b),anchors(it),m.T(prefix),m.T(history),m.T(current),m.I(q))
def data_batch(z,cmp,ix,q,t,perm):
    n=len(ix);x=feat(tuple(s[ix] for s in cmp),z['prefix'][ix],z['history'][ix],z['current'][ix],q)
    y=old.lab_targets(z['prefix'][ix],z['qfee'][ix,t,q],z['vd'][ix],z['vfee'][ix],z['bv'][ix],z['bc'][ix],z['yb'][ix],z['by'][ix],cmp[3][ix]>0)
    lr=np.stack((m.L[q],m.R[q]),1)
    def pull(t):return m.T(z['traces'][ix[:,None],t[:,None],lr])
    return x,pull(t),pull(1-t),m.I(z['z'][ix,t,q]),m.T(y),m.I(perm)
def loss(net,mode,batch):
    x,tr,trnext,sym,y,perm=batch;a=net.before(x);b=net.read(a,tr,sym);f=a['forecast'];sc=net.scale;cd=tr[:,1]-tr[:,0]
    def hub(p0,t0):
        d=(p0-t0)/sc;return F.smooth_l1_loss(d,torch.zeros_like(d))
    facts=hub(f,tr[:,None])
    if mode=='facts':extra=hub(f[:,:,1],tr[:,None,1])
    else:extra=hub(f[:,:,1]-f[:,:,0],(cd if mode=='fusion' else cd[perm])[:,None])
    future=hub((b['post'][:,:,None,None]*f).sum(1),trnext)
    target=torch.stack((y.clamp_min(0),(-y).clamp_min(0)),-1)/4
    def utility(mm):
        v=values(mm);comp=v[:,ER]-v[:,EL];rt=y[:,ER]-y[:,EL]
        return F.binary_cross_entropy(mm[:,1:],target[:,1:])+0.2*F.mse_loss(comp,rt)
    ul=utility(a['prior'])+utility(b['read'])
    return ul+.20*facts+.20*extra+.15*future
@lru_cache(maxsize=3)
def load(f):
    ck=torch.load(f,weights_only=True,map_location='cpu');ns=[]
    for sd in ck['states']:
        net=Reader();net.load_state_dict(sd);ns.append(net.eval())
    return ns
def save(f,nets,steps):
    with f.open('xb') as o:torch.save(dict(states=[v.state_dict() for v in nets],steps=steps,seeds=SEEDS,modes=MODES),o)
