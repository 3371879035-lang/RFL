from pathlib import Path
import os,sys,math,json
HERE=Path(__file__).resolve().parent;PRE=HERE.parent/'feedback_to_verified_action_v451';sys.path.insert(0,str(PRE))
import model451 as K
from model451 import p,np,torch,nn,fn,tf,N,BUD
S=30; W=K.WIDTH+3; Z=24; SEED=4521210
V451=PRE/'run_30m_20261210'/'ck'/'final.pt'
ROOTS={'actor':12100452000000,'critic':12500452000000,'field':12900452000000,'smoke_actor':13300452000000,'smoke_critic':13700452000000,'smoke_field':14100452000000}
ARMS=['self','ordinary','forced_plan','paid_fixed','forced_ordinary','direct','no_calibration','yoked_ordinary','direct_fixed','v451_self','v451_ordinary','rival_paid','paid_direct']
class Source(p.Source):
    def __init__(self,i,part,out):
        self.i=i;self.seed=SEED;self.tag='blind' if part.endswith('field') else 'trial'
        E=p.E;c=p.rd(E.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'][self.tag]=ROOTS[part];self.cfg=c
        self.S,self.lib,self.ip,self.early,self.late=E.old.ev.sameC((c,out/'world'),i,None)
        self.ag={k:E.old.ev.Learner(E.old.ev.V5/'feedback_v405',i,k) for k in 'UT'}
        self.pr={k:E.old.ev.oldmodel(i,k) for k in 'UT'};self.stuff=p.old.tools447()
class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(W,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,48),nn.SiLU())
        self.key=nn.Linear(48,3*Z);self.q=nn.Linear(48,Z);self.ctx=nn.Linear(48,Z)
        self.sym=nn.Embedding(S+1,Z);self.obs=nn.Linear(48,S);self.base=nn.Linear(Z,1);self.bias=nn.Parameter(tf([-3.,0.,0.]))
        nn.init.normal_(self.key.weight,std=.013);nn.init.zeros_(self.key.bias)
        nn.init.zeros_(self.obs.weight);nn.init.zeros_(self.obs.bias)
        nn.init.zeros_(self.base.weight);nn.init.zeros_(self.base.bias)
    def enc(self,x,a):
        e=self.body(x);ii=torch.arange(len(e));return self.key(e).reshape(len(e),N,3,Z),self.q(e),self.ctx(e[ii,a]),self.obs(e)
    def sampled(self,x,a,lp,q,s):
        k,qq,ctx,obs=self.enc(x,a);ii=torch.arange(len(k))
        v=torch.tanh(ctx+qq[ii,q]+self.sym(s));v0=torch.tanh(ctx+self.sym.weight[S])
        h=torch.einsum('bz,bnkz->bnk',v,k)/math.sqrt(Z)+self.bias
        h0=torch.einsum('bz,bnkz->bnk',v0,k)/math.sqrt(Z)+self.bias
        return h,h0,self.base(v).squeeze(-1),lp[ii,q]+obs[ii,q]
    @torch.inference_mode()
    def all(self,x,a,pr):
        k,qq,c,obs=self.enc(tf(x)[None],torch.tensor([a]));k=k[0];qq=qq[0];c=c[0]
        v=torch.tanh(c+qq[:,None,:]+self.sym.weight[None,:S,:]);v0=torch.tanh(c+self.sym.weight[S])
        h=torch.einsum('qsz,nkz->qsnk',v,k)/math.sqrt(Z)+self.bias
        h0=torch.einsum('z,nkz->nk',v0,k)/math.sqrt(Z)+self.bias
        pi=(tf(np.log(pr.clip(1e-30)))+obs[0]).softmax(-1)
        def value(h):return (torch.sigmoid(h[...,0])*4*torch.tanh(h[...,1])+h[...,2])
        d=value(h).numpy();d[:,:,a]=0.;d0=value(h0).numpy();d0[a]=0.
        return pi.numpy().astype('f8'),d,d0,self.base(v)[:,:,0].numpy()
def context(P,st):
    v=P.view(st);a=v['nom'];F=P.h.F;score=v['score'].copy();score[~np.isfinite(score)]=0.
    x=np.column_stack([v['x'],score,np.arange(N)==a,np.arange(N)==F]).astype('f4')
    pr=(st[0]@P.h.L.reshape(len(st[0]),-1)).reshape(N,S);valid=P.h.valid.copy()
    return x,a,F,pr,valid
def best(vals,valid,anchor):
    s=np.where(valid,vals,-np.inf);mx=s.max(-1);r=s.argmax(-1)
    return np.where(mx==s[...,anchor],anchor,r)
def plan(net,ctx,oldlead):
    x,a,F,pr,legal=ctx;pi,d,d0,base=net.all(x,a,pr)
    dec=int(best(d0,legal,a));route=best(d,legal,a);ii=np.arange(N)[:,None];ss=np.arange(S)[None,:]
    avg=np.einsum('qs,qsn->qn',pi,d);fixed=best(avg,legal,a)
    raw=(pi*(base+d[ii,ss,route])).sum(1)-d0[dec]
    typical=(route[:,:,None]==np.arange(N)[None,None,:]);mass=np.einsum('qs,qsn->qn',pi,typical)
    rivals=[]
    for q in range(N):
        choices=np.flatnonzero(legal & (np.arange(N)!=fixed[q]))
        rivals.append(max(choices,key=lambda n:(mass[q,n],avg[q,n],-int(n))))
    rival=np.array(rivals);ordinary=dec if dec!=F else int(oldlead)
    al=legal.copy();al[F]=False
    top=int(best(raw,al,ordinary));cond=d[ii,ss,rival[:,None]]-d[ii,ss,fixed[:,None]]
    rivalavg=(pi*cond).sum(-1)
    return dict(pi=pi,prior=pr,table=route,fixed=fixed,rival=rival,mass=mass,raw=raw,
        cond=cond,rivalavg=rivalavg,direct=dec,ord=ordinary,top=top,
        switch=(pi*(d[ii,ss,route]-d[ii,ss,fixed[:,None]])).sum(-1),
        anchor=a,F=F,direct_forecast=float(d0[dec]))
def predictors(plan,q):
    pi=plan['pi'][q];active=plan['mass'][q];m=plan['cond'][q];direct=plan['direct']
    return np.array([plan['raw'][q],plan['switch'][q],pi.max(),1-active.max(),1-active[direct],
        -sum(pi*np.log(pi.clip(1e-30)))/np.log(S),np.sqrt(pi@(m-plan['rivalavg'][q])**2),
        plan['direct_forecast'],float(q==plan['top']),float(q==plan['ord'])],dtype='f8')
class Calibration:
    def __init__(self,data=None):self.data=data
    def pred(self,plan,q):
        if self.data is None:return np.array([plan['raw'][q],0.,plan['switch'][q]])
        m,s,w,y=map(np.asarray,self.data)
        return ((predictors(plan,q)-m)/s)@w+y
    @staticmethod
    def fit(d):
        R=d['root'];X=d['features'].astype('f8');Y=d['targets'].astype('f8')
        u,idx,ct=np.unique(R,return_inverse=True,return_counts=True);wt=1/ct[idx];wt/=wt.sum()
        m=wt@X;ym=wt@Y;s=np.sqrt(wt@((X-m)**2));s=np.where(s>1e-9,s,1.)
        z=(X-m)/s;w=np.linalg.solve((z.T*wt)@z+.03*np.eye(z.shape[1]),(z.T*wt)@(Y-ym))
        return Calibration([t.tolist() for t in (m,s,w,ym)])
def actor_save(path,net,steps):
    with path.open('xb') as f:torch.save(dict(model=net.state_dict(),steps=int(steps)),f)
def actor_load(path):
    a=Planner();a.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model']);return a.eval()
