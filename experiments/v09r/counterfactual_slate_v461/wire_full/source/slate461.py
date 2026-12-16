from base461 import *
def choices(v):
    mx=np.max(v,axis=-1)
    return np.where(v[...,0]>=mx-1.e-9,0,v.argmax(axis=-1))
def rows_role(q,a):
    return np.where(q==1,3,4) if a==0 else np.where(q==1,0,np.where(q==a,1,2))
def challenge_part(pr,tbl,q,alt):
    r=rows_role(q,alt);cond=conditioned(pr,tbl,r);pi=tbl['prior'][r]
    mix=(pi[...,None]*cond).sum(-2)
    # Ties are part of the denominator. Evidence is not a freely awarded bonus for a change of mind.
    return pi[...,2,None]*np.maximum(0,cond[...,2,:]-cond[...,0,:])/mix,cond
class MenuDesign:
    @torch.inference_mode()
    def __init__(self,net,space,tbl,cash,bg):
        self.space=space;self.cash=cash;self.bg=bg;self.tbl=tbl;self.net=net
        f=net.encode(T(space.h[None]),T(space.x[None]))[0]
        self.v=net.basev(f).numpy();self.p=net.trial(f).softmax(-1).numpy();self.c=net.cost(f).sigmoid().numpy()
        self.qa=net.qa(f);self.aa=net.aa(f);self.scale=float((2*net.scales.sigmoid())[0])
        self.order=np.argsort(-self.v,kind='stable');self.num=len(self.order)
    @torch.inference_mode()
    def scores(self,ID):
        rows=np.arange(len(ID));n,k=ID.shape;ids=I(ID)
        pz=self.p[ID];vs=self.v[ID];c=self.c[ID]
        rel=torch.tanh(self.qa[ids][:,:,None]+self.aa[ids][:,None]);ad=(rel@self.net.rc.weight.T/4).numpy()
        ad-=np.sum(ad*pz[:,:,None,:],axis=-1,keepdims=True)
        u=np.concatenate((np.zeros((n,k,NZ,1)),vs[:,None,None,:]+self.scale*ad.transpose(0,1,3,2)),axis=-1)
        vd=np.column_stack((np.zeros(n),vs));vc=np.column_stack((np.zeros(n),168*c[:,:,1]));pq=42*c[:,:,0]
        left=self.cash-pq;ix=np.arange(k+1)
        after=self.bg*((left[:,:,None]-vc[:,None])>=168)
        avalid=(ix[None,None,:]==0)|(left[:,:,None]>=168)
        rank=np.where(avalid[:,:,None,:],u+after[:,:,None,:],-1.e10)
        seal=choices(np.where(avalid,vd[:,None,:]+after,-1.e10))
        dry=np.where((ix[None,:]==0)|(self.cash>=168),vd+self.bg*((self.cash-vc)>=168),-1.e10).max(-1)
        g=(pz*rank.max(-1)).sum(-1)-dry[:,None];q=np.argmax(np.round(g,8),axis=1)
        pr=pz[rows,q];w=choices(rank[rows,q]);uu=u[rows,q];ss=seal[rows,q];z=np.arange(NZ)[None,:];rr=rows[:,None]
        delta=np.maximum(0,uu[rr,z,w]-np.maximum(uu[:,:,1],uu[rr,z,ss[:,None]]))
        parts=np.zeros((n,k+1))
        for a in [0,*range(2,k+1)]:
            ew,_=challenge_part(pr,self.tbl,q+1,a);parts[:,a]=(pr*ew*delta*(w==a)).sum(-1)
        price=pq[rows,q]+(pr*vc[rr,w]).sum(-1);want=(self.cash>=42)&(g[rows,q]>1.e-7)
        return np.where(want,parts.sum(-1)/price,0),q+1,want,parts,price
    def select(self):
        picked=[int(self.order[0])];stages=[]
        for k in (2,3):
            pool=self.order[~np.isin(self.order,picked)];ID=np.column_stack([np.broadcast_to(picked,(len(pool),k-1)),pool])
            score,q,want,part,cost=self.scores(ID)
            # pool is already in the published old value order, including its exact tie rule.
            j=int(np.argmax(score));picked.append(int(pool[j]))
            stages.append(dict(ids=list(picked),score=float(score[j]),question=int(q[j]),want=bool(want[j]),per_rival=part[j],predicted_A_fee=float(cost[j]),positive_options=int((score>0).sum()),evaluated=len(pool)))
        return self.order[:3],np.array(picked),stages

def statement(s,q,cash,bg,tbl):
    # Compute the complete executable response for every possible price and visible outcome, before buying.
    k=len(s['v']);ix=np.arange(k+1);base=belief(s,[]);V=np.column_stack((np.zeros(NZ),s['v']+s['scales'][0]*s['adj'][q-1].T))
    price=42*float(s['cost'][q-1,0]);fees=np.r_[np.arange(43),price];left=cash-fees
    vc=np.r_[0.,168*s['cost'][:,1]];B=bg*((left[:,None]-vc)>=168);ok=(ix==0)|(left[:,None]>=168)
    seal=choices(np.where(ok,base+B,-1.e10));tab=choices(np.where(ok[:,None,:],V[None]+B[:,None,:],-1.e10))
    pr=s['pz'][q-1];hz={};support={};parts={};ii=np.arange(NZ)
    for a in [0,*range(2,k+1)]:
        ew,hz[a]=challenge_part(pr,tbl,np.asarray(q),a);margin=np.maximum(0,V[:,a]-np.maximum(V[:,1],V[ii,seal[-1]]))
        support[a]=(hz[a][2]>hz[a][0])&(V[:,a]>V[:,1])
        parts[a]=float(np.sum(pr*ew*margin*(tab[-1]==a)))
    rival=max(parts,key=lambda a:(parts[a],base[a],-a))
    # Canonical fee intervals retain exact alternative nominations instead of duplicating 42 identical lines.
    blocks=[]
    for fee in range(43):
        arr=tab[fee].tolist();pre=int(seal[fee])
        if blocks and blocks[-1][2:]==[pre,arr]:blocks[-1][1]=fee
        else:blocks.append([fee,fee,pre,arr])
    return dict(q=q,rival=rival,supported=bool(parts[rival]>0),p=pr,hz=hz,parts=parts,support=support,
                base=base,post=V,fee_est=price,seal=seal[:43],tab=tab[:43],blocks=blocks)
def publish(c):
    return {k:c[k] for k in ('q','rival','supported','p','hz','parts','support','base','post','fee_est','blocks')}
