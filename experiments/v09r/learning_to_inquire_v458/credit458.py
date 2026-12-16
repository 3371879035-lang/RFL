"""Value the information in an actual question, relative to doing the same paid practice without reading it."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
P457=HERE.parent/'long_feedback_v457';sys.path.insert(0,str(P457))
from arena457 import W,w,m,o,torch,np,p,Counter,data,cat,stamp
import torch.nn as nn
import torch.nn.functional as F
from functools import lru_cache
RUN=P457/'run_8h_20261211';OLD=HERE.parent/'discriminating_practice_v456'/'run_45m_20261211'
READ=RUN/'ck'/'self_08h.pt';ORD=RUN/'ck'/'ordinary_08h.pt'
SEED=4581211; BUD=504; BATCH=4; NS=w.N
BASES={k:v*10**12 for k,v in [('c_train',350),('c_field',390),('cw_train',420),('cw_field',440)]}
W.BASES.update(BASES)
@lru_cache(maxsize=1)
def readers():return m.loadnet(READ),m.loadnet(ORD)
@torch.no_grad()
def encoded(z):
    R=readers()[0];h,it,pa=R.encode(z)
    return h,it,pa,m.expval(R.b(h)),R.base(it)
class Credit(nn.Module):
    def __init__(self):
        super().__init__()
        self.proc=nn.Embedding(9,10);self.sign=nn.Embedding(6,8)
        self.ctx=nn.Sequential(nn.Linear(64+40+40+4+2,64),nn.LayerNorm(64),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(64+18,48),nn.SiLU(),nn.Linear(48,2))
        nn.init.normal_(self.read[-1].weight,std=.008);nn.init.zeros_(self.read[-1].bias)
    def prepare(self,h,it,pa,b,prefix,q):
        n=len(h);ii=torch.arange(n)
        role=torch.stack([(m.I(m.L)[q,None]==torch.arange(4)),(m.I(m.R)[q,None]==torch.arange(4)),
                           (torch.arange(4)==0).expand(n,-1),(torch.arange(4)==1).expand(n,-1)],-1).float()
        val=torch.stack((b,prefix.float()/168),-1).unsqueeze(1).expand(-1,4,-1)
        return self.ctx(torch.cat((h[:,None].expand(-1,4,-1),it,pa[ii,q,None].expand(-1,4,-1),role,val),-1))
    def conditioned(self,ctx,old,token):
        # token has [batch,possible-or-observed symbols]. No game truth or future utility appears here.
        n,k=token.shape
        a=self.proc(token//5);b=self.sign(torch.where(token==NS,5,token%5));fe=torch.cat((a,b),-1)
        f=self.read(torch.cat((ctx[:,None].expand(-1,k,-1,-1),fe[:,:,None].expand(-1,-1,4,-1)),-1))
        offset=torch.logit(.5*old.sigmoid(),eps=1.e-8)
        return f+offset[:,None]
def vals(l):
    v=4*(l[...,0].sigmoid()-l[...,1].sigmoid())
    return torch.cat((torch.zeros_like(v[...,:1]),v[...,1:]),-1)
def lab_targets(prefix,fee,vd,vfee,bv,bc,yb,by,bint):
    # Returns are sums over A and B; the paid-hold baseline is subtracted per source.
    # B's verification charge follows its own eligibility, not whether it was accepted.
    rem=(BUD-prefix-fee)[:,None];sent=rem>=168
    ay=(vd.sum(-1)>0)*yb.mean(-1)*sent
    by0=(bint*(bv.sum(-1)>0)*by.mean(-1))[:,None]
    after=rem-sent*vfee.sum(-1)
    return (ay+by0*(after>=168)-by0*(rem>=168)).astype('f4')
PUB=('h','x','bh','bx','cue','obs','prefix')
def hist_batch(old,ix,rng):
    n=len(ix);q=rng.integers(6,size=n);t=rng.integers(2,size=n);z={k:old[k][ix] for k in PUB}
    enc=encoded(z);y=lab_targets(z['prefix'],old['qfee'][ix,t,q],old['vd'][ix],old['vfee'][ix],old['bv'][ix],old['bc'][ix],old['yb'][ix],old['by'][ix],enc[3].numpy()>0)
    return enc,z['prefix'],q,old['z'][ix,t,q],y
def fresh_batch(buf,ix):
    z={k:buf[k][ix] for k in PUB}
    return encoded(z),z['prefix'],buf['chosen'][ix],buf['sym'][ix],buf['targets'][ix]
def update(nets,opts,old,new,rng,n=64):
    nn0=min(n//2,max(1,round(n*len(new['chosen'])/(1024+len(new['chosen']))))) if new is not None else 0
    batch=hist_batch(old,rng.integers(len(old['roots']),size=n-nn0),rng)
    if nn0:
        B=fresh_batch(new,rng.integers(len(new['chosen']),size=nn0))
        batch=tuple([tuple(torch.cat((u,v)) for u,v in zip(batch[0],B[0]))]+[np.concatenate((u,v)) for u,v in zip(batch[1:],B[1:])])
    (h,it,pa,b,oldv),prefix,q,z,y=batch
    y=m.T(y);l,r=m.I(m.L),m.I(m.R);real=y[:,r]-y[:,l]
    targets=torch.stack((y.clamp_min(0),(-y).clamp_min(0)),-1)/4
    losses=[]
    for i,(net,opt) in enumerate(zip(nets,opts)):
        e=net.prepare(h,it,pa,b,m.T(prefix),m.I(q))
        logits=net.conditioned(e,oldv,m.I(z if i==0 else np.full(len(z),NS))[:,None])[:,0]
        v=vals(logits);d=v[:,r]-v[:,l]
        # A proper signed-moment loss plus real within-case paired differences. No positive-only rows.
        lm=F.binary_cross_entropy_with_logits(logits[:,1:],targets[:,1:])
        ld=F.mse_loss(d,real);loss=lm+.20*ld
        opt.zero_grad();loss.backward();opt.step();losses.append([float(t.detach()) for t in (loss,lm,ld)])
    return losses
def save(f,nets,step):
    with f.open('xb') as h:torch.save(dict(state=[v.state_dict() for v in nets],steps=step),h)
@lru_cache(maxsize=1)
def load(f):
    pack=torch.load(f,weights_only=True,map_location='cpu');nets=[Credit(),Credit()]
    for n,s in zip(nets,pack['state']):n.load_state_dict(s);n.eval()
    return nets
def prepare_reader(net,pub,bu=None):
    preds=m.forecasts(net,pub);bu=preds['b'] if bu is None else bu
    P=dict(preds,b=max(0.,bu));bal=BUD-int(pub['prefix'])
    K=m.plan(P,bal,range(6));v=K['val'];I=K['info_matrix']
    D=np.array([max(range(6),key=lambda d:(round(float(v[d,q]),8),float(I[d,q]),-d)) for q in range(6)])
    Q=np.arange(6);pr=P['pr'][D];lk=P['lik'][D,:,Q];pz=P['mix'][D,Q]
    def direct_values(cash):return np.where((np.arange(4)==0)|(cash[...,None]>=168),
            P['base']+((cash[...,None]-P['ac'])>=168)*P['b'],-1.e8)
    dry=direct_values(np.array(float(bal))).max()
    paid=direct_values(bal-P['qc']).max(-1);cash=paid-dry
    assert max(cash)<1.e-7
    return dict(D=D,Q=Q,pr=pr,lk=lk,mix=pz,table=K['dec_all'][D,Q],seal=K['unread_all'],direct=K['direct'],q=K['q'],
                ask=K['ask'],v=v[D,Q]-dry,info=I[D,Q],cash=cash,bu=float(bu),balance=bal)
@torch.inference_mode()
def plan_all(nets,pub,ordinary=False):
    parent,ordr=readers();P=prepare_reader(parent,pub);O=prepare_reader(ordr,pub,P['bu']) if ordinary else None
    h,it,pa,b,old=encoded({k:np.array([pub[k]]) for k in PUB});pref=m.T(np.repeat(pub['prefix'],6));both=[]
    for j,net in enumerate(nets):
        e=net.prepare(h.expand(6,-1),it.expand(6,-1,-1),pa.expand(6,-1,-1),b.expand(6),pref,torch.arange(6))
        sy=torch.arange(NS)[None].expand(6,-1) if j==0 else torch.full((6,1),NS)
        scores=vals(net.conditioned(e,old.expand(6,-1,-1),sy)).numpy().astype(float)
        if j:scores=np.broadcast_to(scores,(6,NS,4))
        z=np.arange(NS)[None];q=np.arange(6)[:,None]
        diff=scores[q,z,P['table']]-scores[q,z,P['seal'][:,None]]
        inf=(diff*P['mix']).sum(1);total=inf+P['cash']
        q0=max(range(6),key=lambda q:(round(float(total[q]),8),P['info'][q],-q))
        both.append(dict(q=int(q0),ask=bool(total[q0]>1.e-7 and P['balance']>=42),v=total,inf=inf))
    return dict(R=P,O=O,c=both)
