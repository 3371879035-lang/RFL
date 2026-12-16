from model455 import *
def embedding(net,z,ix):return net.encode(tf(z['h'][ix]),tf(z['x'][ix]))
@torch.no_grad()
def counterfactual(net,z,rng,ix,tick,ordinary):
    n=len(ix);ii=np.arange(n);bud=rng.choice(BUDGETS,n);e=Env(z,ix,bud,np.ones(n,dtype=int) if ordinary else None);emb=embedding(net,z,ix)
    for u in range(tick):
        st=e.state(u);v,*_=scores(net,emb,st);ac=policy(v,st[3],rng,.48)
        if u+1==tick and tick%2:
            # Obtain paid-reader state coverage, not a requirement to buy in the autonomous arm.
            j=np.flatnonzero(st[3][:,K+1:].any(1));ac[j]=K+1+np.where(st[3][j,K+1:],rng.random((len(j),K)),-1).argmax(1)
        e.advance(u,ac,st[3])
    st=e.state(tick);cur,mem,attr,can=st;W=1+2*K
    fork=e.expand(W);ef=emb.repeat_interleave(W,dim=0);mask=can.repeat(W,axis=0)
    cmd=np.tile(np.arange(W),n);cmd=np.where(mask[fork.u,cmd],cmd,0);fork.advance(tick,cmd,mask)
    for u in range(tick+1,2*T):
        st2=fork.state(u);v,*_=scores(net,ef,st2);ac=policy(v,st2[3],None,0);fork.advance(u,ac,st2[3])
    G=fork.outcomes().mean(1).reshape(n,W);d=(G-G[:,0,None])[:,1:]
    d=d.reshape(n,2,K).transpose(0,2,1);valid=can[:,1:].reshape(n,2,K).transpose(0,2,1)
    visit=int(tick//2>=3)
    sh=z['ss'][ix,cur,visit]
    # A paid query is not its own target: after buying one predict a separate future probe tape.
    if tick%2:sh=z['sn'][ix,cur,visit]
    vv=z['vs'][ix,cur,visit];g=((vv%5-2).sum(-1)>0);yg=g*z['yy'][ix,cur,visit].mean(-1)
    return cur,mem,attr,d,valid,sh,yg
def learn(net,opt,z,rng,batch=32,ordinary=False):
    ix=rng.integers(len(z['h']),size=batch);tick=int(rng.integers(12))
    c,mem,attr,d,valid,sh,yg=counterfactual(net,z,rng,ix,tick,ordinary)
    act,sym,ig=net.see(embedding(net,z,ix),c,mem,attr)
    primary=(signed_loss(act,d)*tf(valid)).sum()/max(1,valid.sum())
    pred=nn.functional.cross_entropy(sym.reshape(-1,S),torch.as_tensor(sh.flatten(),dtype=torch.long));imm=signed_loss(ig,yg).mean()
    loss=primary+.25*pred+.35*imm
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return np.array([float(loss.detach()),float(primary.detach()),float(pred.detach()),float(imm.detach()),valid.sum(),int(((d!=0)&valid).sum())])
