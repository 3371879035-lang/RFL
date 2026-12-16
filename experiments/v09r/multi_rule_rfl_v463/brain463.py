"""Public-only. No simulator, root ID, law, phase, branch, grade or random generator."""
import numpy as np
FEE=.012
def norm(v):return v/v.sum()
def arg(v):return int(np.argmax(v))
class Brain:
    def __init__(self,m):
        self.rules=m['rules'];self.fixed=m['fixed'];self.q=np.array(m['Q']);self.x=np.array(m['X'])
        self.U=np.array(m['U']);self.z=np.array(m['Z']);self.I=np.eye(6)[self.z]
        self.freq=norm(self.I.sum(0));self.nb=np.array(m['neighbors']);N=np.array(m['T_counts'])
        self.globalT=(N+2*self.freq)/(N.sum(1)[:,None]+2)
        def smooth(raw):
            raw=np.array(raw);p=raw.copy().astype(float)
            for z in range(6):
                ct=raw[self.z==z].sum(0)+.25
                p[self.z==z]=(raw[self.z==z]+3*ct/ct.sum(-1,keepdims=True))/(raw[self.z==z].sum(-1,keepdims=True)+3)
            return p
        self.P=smooth(m['P']);self.O=smooth(m['O'])
    def enter(self,x,mem=None,mode='full'):
        # Static surface conditions stratify the transition; identical context is not new evidence each turn.
        k=np.exp(-.6*np.sum(self.x[:,:3]!=np.array(x[:3]),axis=1))
        mass=k@self.I;pi=norm(mass)
        ii,jj=self.nb.T;N=self.I[ii].T@(k[ii,None]*self.I[jj]);T=(N+6*self.globalT)/(N.sum(1)[:,None]+6)
        applicable=mem is not None and mem['scope']==x[1:3] and mode!='clear'
        if applicable:pi=np.array(mem['type_posterior'])@(np.eye(6) if mode=='inherit' else T)
        b=k*pi[self.z]/mass[self.z]
        if x[3] is not None:b*=np.exp(-1.1*(self.x[:,3]!=x[3][0])-.7*np.sum(self.x[:,4:]!=x[3][1:],axis=1))
        b=norm(b);claim=mem['claim'] if applicable else None
        if claim is not None and mode=='single' and not set(claim).issubset(self.allowed(mode)):claim=None
        active=claim is not None and self.strength(b,claim)>=.5
        return b,claim,active
    def allowed(self,mode):
        return sorted({0,self.fixed or 1}) if mode=='single' else list(range(len(self.rules)))
    def strength(self,b,c):
        return float(b@(self.U[:,c[0]]>self.U[:,c[1]]))
    def decision(self,b,allowed,withdraw=None):
        a=[i for i in allowed if i!=withdraw];return a[arg(b@self.U[:,a])]
    def plan(self,b,claim,active,mode='full'):
        al=self.allowed(mode);Q=[i for i,(l,r,_) in enumerate(self.q) if l in al and r in al]
        p=self.P[:,Q,:];n,q,s=p.shape;f=p.reshape(n,-1);J=b[:,None]*f
        mass=J.sum(0);G=J.T@self.U[:,al];base=self.decision(b,al);v0=float(b@self.U[:,base])
        if active:
            win=(self.U[:,claim[0]]>self.U[:,claim[1]]).astype(float);w1=win@J<.5*mass
            G[w1,al.index(claim[0])]=-np.inf
        first=np.argmax(G,axis=1);v1=G.max(1)
        if mode=='one':
            i=arg(v1.reshape(q,s).sum(1));j=i;follow=np.zeros(s,bool);net=v1.reshape(q,s)[i].sum()-v0-FEE
        else:
            # Same empirical situation persists across both probes. Integrate product *inside* the mixture.
            pairmass=f.T@J
            G2=np.stack([f.T@(J*self.U[:,a,None]) for a in al],axis=-1)
            if active:
                w2=(f.T@(J*win[:,None])<.5*pairmass)|w1[:,None]
                G2[:,:,al.index(claim[0])][w2]=-np.inf
            nxt=G2.max(-1).reshape(q*s,q,s).sum(-1)-FEE*mass[:,None]
            future=np.maximum(nxt,v1[:,None]).reshape(q,s,q).sum(1)-FEE-v0
            i,j=np.unravel_index(np.argmax(future),future.shape);net=float(future[i,j])
            follow=nxt[i*s:(i+1)*s,j]>v1[i*s:(i+1)*s]+1e-12
        return dict(pre=base,questions=[int(Q[i]),int(Q[j])],ask=bool(net>1e-12),net=float(net),
             forecast=[al[j0] for j0 in first.reshape(q,s)[i]],follow=follow.tolist())
    def update(self,b,q,s,claim,active,wd):
        b=norm(b*self.P[:,q,s]);return b,bool(wd or (active and self.strength(b,claim)<.5))
    def memory(self,x,b,dec,questions,prior_claim,withdraw,scope_ok=True):
        # Positive claim only about a physically tested pair; no transitive invention of a test.
        direct=[]
        for q in questions:
            i,j=map(int,self.q[q,:2])
            if dec in (i,j):
                foil=j if dec==i else i
                if self.strength(b,(dec,foil))>=.5:direct.append(foil)
        c=[dec,max(direct,key=lambda f:float(b@self.U[:,f]))] if direct else None
        if not c and prior_claim and not withdraw and dec==prior_claim[0] and self.strength(b,prior_claim)>=.5:c=prior_claim
        return dict(scope=x[1:3],type_posterior=(b@self.I).tolist(),claim=c,compared=[list(map(int,self.q[j])) for j in questions],
                    claim_probability=self.strength(b,c) if c else None)

