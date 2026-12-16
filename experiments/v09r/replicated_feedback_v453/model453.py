from world453 import *
import math
M=6;S=20;A=98;H=252;Y=np.arange(-2,3,dtype='f8');R=4;NY=12;WIDTH=16
ARMS=['self','ordinary','yoked_ordinary','paid_fixed','forced_plan','forced_fixed','forced_ordinary','direct','old_space','v451']
class Latent(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(H,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,40),nn.SiLU());self.mix=nn.Linear(40,M)
        self.action=nn.Sequential(nn.Linear(A,48),nn.SiLU(),nn.Linear(48,32))
        self.f=nn.Sequential(nn.Linear(72,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.o=nn.Linear(48,M*S);self.y=nn.Linear(48,M*5);self.cost=nn.Linear(48,1)
        with torch.no_grad():
            self.y.weight.mul_(.3);self.cost.weight.mul_(.15);self.cost.bias.fill_(1.)
    def atoms(self,h,x,lp):
        c=self.context(h);w=self.mix(c).log_softmax(-1);n=x.shape[1]
        e=self.f(torch.cat([c[:,None,:].expand(-1,n,-1),self.action(x)],-1))
        o=self.o(e).reshape(-1,n,M,S).log_softmax(-1)
        y=(self.y(e).reshape(-1,n,M,5)+lp[:,:,None,:]).log_softmax(-1)
        cost=(self.cost(e).squeeze(-1).sigmoid()*42)
        return w,o,y,cost
def save(f,net,step):
    with f.open('xb') as o:torch.save(dict(model=net.state_dict(),step=step),o)
def load(f):
    n=Latent();n.load_state_dict(torch.load(f,map_location='cpu',weights_only=True)['model']);return n.eval()
def trainstep(net,opt,z,rng,wts):
    ids=rng.choice(len(wts),32,replace=True,p=wts)
    h,x,lp,qx,s,mask,cnt,cost,oldF=[z[k][ids] for k in ('h','x','lp','qx','sym','m','cnt','fee','anchor')]
    x=np.concatenate([qx[:,None],x],axis=1);lp=np.concatenate([np.zeros((len(ids),1,5),'f4'),lp],axis=1)
    logw,ol,yl,cp=net.atoms(tf(h),tf(x),tf(lp))
    obs=torch.as_tensor(s,dtype=torch.long);ii=torch.arange(len(ids))
    lo=ol[:,0].transpose(1,2)[ii[:,None],obs] # batch, repeat, mode
    seq=-torch.logsumexp(logw+lo.sum(1),-1)/R
    # One paid receipt at deployment, not a posterior conditioned on all four shadow replicas.
    posterior=(logw[:,None,:]+lo).log_softmax(-1)
    without=torch.logsumexp(logw[:,None,:,None]+yl[:,1:],2)
    after=torch.logsumexp(posterior[:,:,None,:,None]+yl[:,None,1:],3)
    hist=tf(cnt)/NY;valid=tf(mask & ~oldF);den=valid.sum(1).clamp_min(1)
    ce0=(-(hist*without).sum(-1)*valid).sum(1)/den
    ce1=(-(hist[:,None]*after).sum(-1).mean(1)*valid).sum(1)/den
    err=(((cp[:,1:]-tf(cost))/42).square()*valid).sum(1)/den
    loss=(.55*seq+.5*ce0+.5*ce1+.3*err).mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return float(loss.detach())
def pass_prob(y):
    # Exact discrete convolution of four independent ordinary applications conditional on a hypothesis.
    n,m,k=y.shape;a=y.reshape(n*m,k);b=a.copy()
    for t in range(3):
        out=np.zeros((len(a),b.shape[1]+4))
        for j in range(5):out[:,j:j+b.shape[1]]+=a[:,j,None]*b
        b=out
    return b[:,9:].sum(1).reshape(n,m)
@torch.inference_mode()
def atoms(net,h,E,lp):
    w,o,y,fee=net.atoms(tf(h[None]),tf(E.features[None]),tf(lp[None]))
    w,o,y=(v[0].exp().numpy().astype('f8') for v in (w,o,y));fee=fee[0].numpy().astype('f8')
    f=E.pos[E.F];y[f]=0;y[f,:,2]=1;fee[f]=0
    return w,o,y,fee
def winner(x,f):
    a=np.asarray(x).argmax(-1);return np.where(np.asarray(x)[...,f]==np.asarray(x).max(-1),f,a)
def preplan(E,spent,aa,old_only=False):
    w,o,y,fee=aa;ix=np.flatnonzero(E.ids<16) if old_only else np.arange(len(E.ids));ids=E.ids[ix];f=int(np.flatnonzero(ids==E.F)[0])
    o=o[ix];y=y[ix];fee=fee[ix];mu=y@Y;av=pass_prob(y)*mu
    p=np.einsum('m,qms->qs',w,o);post=(w[None,:,None]*o).transpose(0,2,1)/p[:,:,None]
    base=(w@av.T)*np.maximum(0,1-(spent+4*fee)/BUD);di=int(winner(base,f))
    qlist=np.arange(len(ids))!=f
    alt0=int(np.where(qlist,base,-np.inf).argmax());ordq=di if di!=f else alt0
    discount=np.maximum(0,1-(spent+fee[:,None]+4*fee[None,:])/BUD)
    vals=(post@av.T)*discount[:,None,:]
    table=winner(vals,f);marg=(w@av.T)*discount
    fixed=winner(marg,f)
    ss=np.arange(S)[None,:];qs=np.arange(len(ids))[:,None]
    ev=(p*vals[qs,ss,table]).sum(1)-base[di];ev[f]=-np.inf
    top=int(ev.argmax());fx=int(fixed[top]);mass=np.bincount(table[top],weights=p[top],minlength=len(ids))
    rival=max((i for i in range(len(ids)) if i!=fx),key=lambda j:(mass[j],marg[top,j],-j))
    return dict(q=int(ids[top]),oq=int(ids[ordq]),a=int(ids[di]),fix=int(ids[fx]),riv=int(ids[rival]),buy=bool(ev[top]>0),obuy=bool(ev[ordq]>0),
        topv=float(ev[top]),ov=float(ev[ordq]),table=ids[table[top]],otable=ids[table[ordq]],cond=post[top]@(mu[rival]-mu[fx]),prior=float(w@(mu[rival]-mu[fx])),
        prob=p[top],next_prob=post[top]@o[top],cond_dist=np.stack([post[top]@y[j] for j in (rival,fx)],1),
        weights=w,q_likelihood=o[top],rival_mode_mean=mu[rival],fixed_mode_mean=mu[fx],
        prior_dist=np.stack([w@y[j] for j in (rival,fx)]),prior_y=float(w@mu[rival]),prior_fx=float(w@mu[fx]))
