"""Learn the value of submitting a whole policy to practice, not the value of adopting it sight unseen."""
import os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'replicated_feedback_v453'
sys.path.insert(0,str(PREV))
import model453 as m
import world453 as w
from world453 import p,np,torch,nn,tf,BUD,Counter
OLD=PREV/'run_30m_20261210'/'ck'/'final.pt'
SEED=4541210
ROOTS={k:a*10**10+454000000 for k,a in zip(('reader','bidder','field','smoke_reader','smoke_bidder','smoke_field'),(1810,1870,1930,1990,2050,2110))}
NOBS=25; NO=NOBS; X=135
ARMS=['self','ordinary','yoked_ordinary','same_fee_unread','direct_only','forced_read','forced_unread','v453','v451','old_direct','under_learned','under_old','under_random']
def uniq(xs):return list(dict.fromkeys(map(int,xs)))
class Source(p.Source):
    def __init__(self,i,part,out):
        self.i=i;self.seed=SEED;self.tag='blind' if part.endswith('field') else 'trial'
        E=p.E;c=p.rd(E.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'][self.tag]=ROOTS[part];self.cfg=c
        self.S,self.lib,self.ip,self.early,self.late=E.old.ev.sameC((c,out/'world'),i,None)
        self.ag={k:E.old.ev.Learner(E.old.ev.V5/'feedback_v405',i,k) for k in 'UT'}
        self.pr={k:E.old.ev.oldmodel(i,k) for k in 'UT'};self.stuff=p.old.tools447()
def sites(E,n):
    return [(t,a,b,base) for j,(t,a,b) in enumerate(E.ps[int(n)]) if b!=(base:=E.carry[j][2] if j<2 else a)]
def feature(E,aa,old):
    weights,_,y,fee=aa;mu=(y@m.Y)@weights;gate=m.pass_prob(y)@weights
    sx=[]
    for i,n in enumerate(E.ids):
        ds=sites(E,n);z=w.point(*ds[0],E.src['original']) if ds else np.zeros(32)
        sx.append(np.r_[E.features[i],z,mu[i],gate[i],fee[i]/42,n==old['a'],n==old['oq']])
    return np.asarray(sx,'f4'),mu
def local(E,n,f,u):
    s=0
    for t,*_ in sites(E,n):
        if t>=len(f['tr']) and t>=len(u['tr']):continue
        s=max(s,1)
        if t<min(len(f['tr']),len(u['tr'])):
            if f['sub'][t]!=u['sub'][t]:s=max(s,2)
            if f['tr'][t][2]!=u['tr'][t][2]:s=max(s,3)
        for j in (t+1,t+2):
            if (j<len(f['tr']))!=(j<len(u['tr'])) or (j<min(len(f['tr']),len(u['tr'])) and f['tr'][j][0][1:9]!=u['tr'][j][0][1:9]):s=4
    return s
def block(d,k):return nn.Sequential(nn.Linear(d,k),nn.LayerNorm(k),nn.SiLU(),nn.Linear(k,k),nn.SiLU())
class Reader(nn.Module):
    def __init__(self):
        super().__init__();self.h=block(252,32);self.x=block(X,24);self.mix=block(104,64);self.s=nn.Embedding(NO+1,16);self.out=nn.Sequential(nn.Linear(80,48),nn.SiLU(),nn.Linear(48,10))
        with torch.no_grad():self.out[-1].bias.copy_(tf([-4,-4,-3,-3,0]*2))
    def enc(self,h,a,b,q):return self.mix(torch.cat([self.h(h),self.x(a),self.x(b),self.x(q)],-1))
    def decode(self,e,s):return self.out(torch.cat([e,self.s(s)],-1)).reshape(*s.shape,2,5)
class Bidder(nn.Module):
    def __init__(self):
        super().__init__();self.h=block(252,40);self.x=block(X,32);self.mlp=nn.Sequential(nn.Linear(40+96+9,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,40),nn.SiLU(),nn.Linear(40,8))
        with torch.no_grad():self.mlp[-1].bias.fill_(-4)
    def forward(self,h,a,b,o,v):return self.mlp(torch.cat([self.h(h),self.x(a),self.x(b),self.x(o),v],-1))
def save(f,net,step):
    with f.open('xb') as o:torch.save(dict(model=net.state_dict(),step=step),o)
def load(f,cls):
    net=cls();net.load_state_dict(torch.load(f,weights_only=True,map_location='cpu')['model']);return net.eval()
def fixed_rows(E,x,h,b,o,ids):
    ids=list(map(int,ids));n=len(ids)
    return np.repeat(h[None],n,0),x[[E.pos[a] for a in ids]],np.repeat(x[[E.pos[b]]],n,0),np.repeat(x[[E.pos[o]]],n,0)
@torch.inference_mode()
def tables(r,E,xx,h,b,o,spent):
    ids=E.ids;n=len(ids);hh,a,bb,oo=map(tf,fixed_rows(E,xx,h,b,o,ids))
    symbols=torch.arange(NO+1).repeat(n,1);allv=[];tabs=[]
    for qx in (a,oo):
        enc=r.enc(hh,a,bb,qx);out=r.decode(enc[:,None,:].expand(-1,NO+1,-1),symbols).sigmoid().numpy()
        raw=2*(out[:,:,:,0]-out[:,:,:,1])
        prices=(qx[:,-3].numpy()*42)[:,None]*np.ones((1,NO+1))
        # NO also precommits an unread nomination for the same paid query.
        cost=spent+prices[:,:,None]+168*out[:,:,:,4]
        val=raw*(1-cost/BUD);val[ids==E.F,:,0]=0
        if b==E.F:val[:,:,1]=0
        stack=np.stack([np.zeros_like(val[:,:,0]),val[:,:,0],val[:,:,1]],-1);idx=stack.argmax(-1)
        tabs.append(np.choose(idx,[np.full((n,NO+1),E.F),np.broadcast_to(ids[:,None],idx.shape),np.full((n,NO+1),b)]))
        gain=stack.max(-1);allv.extend([gain[:,NO],gain[:,:NO].mean(1),gain[:,:NO].max(1),gain[:,:NO].min(1)])
    return np.array(tabs),np.array([*allv,np.full(n,spent/BUD)],'f4').T
@torch.inference_mode()
def bids(net,E,x,h,b,o,v):
    z=net(*map(tf,fixed_rows(E,x,h,b,o,E.ids)),tf(v)).sigmoid().numpy()
    val=4*(z[:,0:6:2]-z[:,1:6:2]);val[E.pos[b],0]=0
    val[E.pos[E.F],1:]=-np.inf
    return val,z[:,6]-z[:,7]
def decision(E,val,typeid):
    d=np.argmax(val[:,0]);t=np.argmax(val[:,typeid])
    return (typeid,int(E.ids[t])) if val[t,typeid]>val[d,0] else (0,int(E.ids[d]))
def learn(net,opt,z,ww,rng,phase):
    I=rng.choice(len(ww),96,p=ww);K=len(I);ii=np.arange(K);h,a,b,o=[tf(z[k][I]) for k in ('h','x','xb','xo')]
    if phase=='reader':
        roles=rng.integers(2,size=K);reps=rng.integers(2,size=K);none=rng.random(K)<.28
        sy=z['sy'][I][ii,roles,reps].copy();sy[none]=NO
        q=torch.where(torch.tensor(roles==0)[:,None],a,o)
        logits=net.decode(net.enc(h,a,b,q),torch.as_tensor(sy,dtype=torch.long))
        yy=z['y'][I].astype('f4');gate=z['gate'][I][ii,reps];fee=z['verify'][I][ii,reps]
        pos=yy.clip(0).mean(-1)/2;neg=(-yy).clip(0).mean(-1)/2
        target=tf(np.stack([pos*gate,neg*gate,pos,neg,fee/168],-1))
    else:
        logits=net(h,a,b,o,tf(z['v'][I]));target=tf(z['target'][I])
    loss=nn.functional.binary_cross_entropy_with_logits(logits,target)
    opt.zero_grad(set_to_none=True);loss.backward();opt.step();return float(loss.detach())
