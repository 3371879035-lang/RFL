from pathlib import Path
import sys,io,json,gzip,time
from collections import Counter
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P0=E.parent/'longitudinal_feedback_credit_v370'
sys.path[:0]=[str(P0),str(ROOT/'src')]
import arena370 as old
from arena370 import B,np,read,save,rd,log
import rfl_costed_observation_v371 as nn
C=read(E/'contract.json');R=E/'run1';K=C['histories']
class DispatchStudy(old.Arena):
    def __init__(self,i,cfg=C):
        self.cfg=cfg;C=cfg
        super().__init__(i,io.StringIO());self.seed=C['seed']+i
        s=self.s;s.seed=self.seed;s.arena=B.old.v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={}
        b=old.C['history_bout'];self.H=rd(old.prev.LAST/f'{i}_{b}_weights.npz');self.support=rd(old.HIST/f'{i}_{b}_support.npz')
        waves=read(old.R/'exit.json')['waves'];w=rd(old.R/f'{i}_{waves}_final.npz')
        self.inherited={k:old.model.decode(w[k+'_direction_info_portfolio']) for k in K}
    def frame(self,ph,b):
        C=self.cfg
        n=C['phases'][ph]//6;s=self.s;two=[]
        for side in (0,1):
            bags=[s.arena.allocate(C['starts'][ph]+side*C['side']+z*C['stride']+b*n,n,reg) for z,reg in enumerate(('A','B','C'))]
            ids=[r for tri in zip(*bags) for r in tri]
            s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*(2*list(C['phases']).index(ph)+side)+997*b,len(ids)),strict=True))
            if side:
                for r in ids:s.arena.specs[r]=B.legacy_tight(s.arena.specs[r])
            two.append(ids)
        ids=[r for row in zip(*two) for r in row];mem=self.start_at(0)
        f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem);s0=self.support
        _,_,full,di=B.alternatives(self.head,dict(z=d,x=s0['x'],pre=pre,u=s0['u'],e=s0['e'],b=B.influence(phi,s0['phi'],mem.P)))
        h,l=self.counterexample_prior.read(B.design(d,pre,full));orig=pre>0;ok=di==0
        features=np.column_stack((np.ones(len(h)),(h[:,1:]-self.H['center'])/self.H['radius']))
        ix=np.flatnonzero(ok);at=f['at'];roots=np.array([ids[j] for j in at]);goal=np.asarray(gs);pred={}
        for k in K:
            p=old.model.pred(features,l+h@self.H[k][0],self.inherited[k])
            m=(1-2*orig.astype(int))*(p[:,2]-p[:,0]);tie=orig^(p[:,2]>p[:,0])
            pred[k]=dict(x=nn.features(features,m,goal),margin=m,tie=tie,goal=goal)
        log(self.f,'opportunity',ph=ph,b=b,eligible=roots[ix].tolist(),offered=np.asarray(a)[ix].tolist())
        return dict(ids=ids,roots=roots,f=f,a=a,ok=ok,orig=orig,goal=goal,ix=ix,h=h,l=l,pred=pred)
    def notice(self,P,ix,mask):
        # Exact legacy PUBLIC field, not the scheduler's jobs, cutoff or disturbance/event tape.
        out=np.full(len(ix),-1,int)
        for n in np.flatnonzero(mask):
            root=int(P['roots'][ix[n]])
            out[n]=self.s.arena.specs[root].view(root).x[5]
        return out
    def outcomes(self,ph,P,ix,all_tasks):
        # Signed utility is made only from two independently completed physical routes on a root.
        yy=[];z0=[];z1=[];n0=[];n1=[]
        before=Counter(self.cost)
        for j in ix:
            u,n,m,a,b=self.paired(ph,P,int(j))
            yy.append(u);z0.append(a);z1.append(b);n0.append(n);n1.append(m)
        fixed=Counter();prefix_only=len(P['ids'])-len(ix)
        if all_tasks:
            at={int(z):j for j,z in enumerate(P['f']['at'])};selected=set(map(int,ix));prefix_only=0
            for z,r in enumerate(P['ids']):
                j=at.get(z);f=P['f']
                if j in selected:continue
                if j is None:
                    t=f['ts'][z];key=None if t<0 else B.path_key(t,f['s0'][z] if t==0 else f['s1'][z])
                else:key=(1,int(P['a'][j])) if P['orig'][j] else None
                ep=f['ep'][z] if key is None else B.p.Port(*self.native_args(r),when=key[0],move=key[1])
                if key is not None:prefix_only+=1
                out,n,_=self.path(r,ph,key,ep,f['op'][z],f['arr'][z]);fixed[str(int(out))]+=1
        co=Counter(self.cost)-before
        co.update(prefix_only=prefix_only,physical_steps=co['steps']+prefix_only,physical_pairs=len(ix),opened=len(P['ids']))
        return {k:np.asarray(v,int) for k,v in dict(y=yy,z0=z0,z1=z1,n0=n0,n1=n1).items()},dict(co),dict(fixed)
def cut(p,ix):return {z:v[ix] for z,v in p.items()}
def public(P,ix):
    pos=P['f']['at'][ix]
    flatten=lambda p:[*p[0],p[1]]
    return dict(root=P['roots'][ix],h=P['h'][ix],l=P['l'][ix],op=np.array([flatten(P['f']['op'][i]) for i in pos]),arr=np.array([flatten(P['f']['arr'][i]) for i in pos]),orig=P['orig'][ix],goal=P['goal'][ix],offer=np.asarray(P['a'])[ix])
