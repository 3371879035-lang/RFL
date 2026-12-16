from pathlib import Path
import sys
E=Path(__file__).resolve().parent;ROOT=E.parents[2]
sys.path[:0]=[str(E.parent/'conditional_bundle_credit_v364'),str(ROOT/'src')]
import base364 as B
from base364 import np,torch,read,save,log,io,gzip,time,traceback,Counter,ProcessPoolExecutor
from material364 import rd
from rfl_disagreement_practice_v365 import slates,representatives,probabilities,draw,update,whole
C=read(E/'contract.json');EV=E/'run1';HIST=B.R/'histories';V=np.array([-1.,0.,1.])
HISTORIES=C['histories'];METHODS=C['methods'];N=C['questions']
def lottery(i,b,k):
    return np.random.default_rng(np.random.SeedSequence([C['lottery_seed'],i,b,HISTORIES.index(k)]))
class Arena(B.Base):
    def __init__(self,i,stream):
        B.p.Study.__init__(self,i,io.StringIO())
        self.f=stream;self.seed=C['seed']+i;s=self.s
        s.seed=self.seed;s.arena=B.old.v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
        for j,(ph,(start,n)) in enumerate(C['banks'].items()):
            bags=[s.arena.allocate(start+h*C['stride'],n,z) for h,z in enumerate(C['zones'])]
            ids=self.ids[ph]=[r for row in zip(*bags) for r in row]
            s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(ids)),strict=True))
            if ph.endswith('_tight'):
                for r in ids:s.arena.specs[r]=B.legacy_tight(s.arena.specs[r])
        for a in ('N','W'):B.load(self.proposers[a].net,B.p.R/f'{i}_actor_{a}.npz')
        B.load(self.timers['A'].net,B.p.R/f'{i}_A_4608.npz')
        self.prior350=B.Challenger(self.seed,B.old.C['lr']);B.load(self.prior350.net,B.old.R/f'{i}_A_{B.old.LAST}.npz')
        self.kept349=read(B.p.R/f'{i}.json')['keep']['A']
        self.priors={'A':B.ProposalHead(self.seed,B.v353.C['lr'])};B.load(self.priors['A'].net,B.v353.R/f'{i}_A_{B.v353.LAST}.npz')
        self.calibrators={'F':B.Calibrator(self.seed,B.ancestor.C['lr'])};B.load(self.calibrators['F'].net,B.ancestor.R/f'{i}_F_{B.ancestor.LAST}.npz')
        self.inc=B.Learner(self.seed,B.ancestor.C['lr']);self.chal=B.Learner(self.seed,B.ancestor.C['lr'])
        B.load(self.inc.net,B.v355.R/f'{i}_U_{B.v355.LAST}.npz');B.load(self.chal.net,B.v356.R/f'{i}_G_{B.v356.LAST}.npz')
        self.fr=B.Ranker(B.v357.C['rank_lr'],B.v357.C['prior_precision']);B.load(self.fr.net,B.v357.R/f'{i}_T_{B.v357.LAST}.npz')
        self.hist=B.Calibrator(self.seed,B.v357.C['gate_lr']);B.load(self.hist.net,B.v357.R/f'{i}_gate_{B.v357.LAST}.npz')
        self.head,self.counterexample_prior=B.models(i)
        log(self.f,'origin',i=i,seed=self.seed,world=s.world)
    def pre(self,ph,b,t,H,s):
        n=C['per_bout'][ph];ids=self.ids_for(ph)[b*n:(b+1)*n]
        mem=self.start_at(t)
        f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=B.influence(phi,s['phi'],mem.P))
        _,_,full,di=B.alternatives(self.head,row);pub=B.design(d,pre,full);h,l=self.counterexample_prior.read(pub)
        orig=pre>0;ok=di==0;assert np.array_equal(ok,orig==(full>0))
        mats={};sizes={}
        for k,st in H.items():
            vec=np.row_stack((st['W'][None,:,:]@V,st['vec']))
            mats[k]=orig[:,None]^(ok[:,None]&((l@V)[:,None]+h@vec.T>0))
            sizes[k]=np.r_[0,st['mask'].sum(1)].astype(int)
        z=f['at'];roots=[ids[j] for j in z]
        np.savez_compressed(EV/f'{self.i}_{b}_{ph}_actions.npz',root=roots,h=h,l=l,ok=ok,orig=orig,goal=gs,
            **{k:np.packbits(m,axis=1,bitorder='little') for k,m in mats.items()})
        log(self.f,'pre',ph=ph,bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),full=full.tolist())
        return dict(ids=ids,f=f,a=a,goal=gs,ok=ok,roots=roots,M=mats,sizes=sizes)
    def paired(self,ph,P,j):
        f=P['f'];z=int(f['at'][j]);r=P['ids'][z];o,rr=f['op'][z],f['arr'][z]
        step=f['ts'][z];assert step<0 or B.path_key(step,f['s0'][z] if step==0 else f['s1'][z]) is None
        y0=self.path(r,ph,None,f['ep'][z],o,rr);y1=self.extra(r,ph,(1,int(P['a'][j])),o,rr,y0)
        return int(B.utility(y0[0],y1[0],P['goal'][j])),y0[1],y1[1],int(y0[0]),int(y1[0])
    def read_panel(self,ph,P):
        f=P['f'];at={int(z):j for j,z in enumerate(f['at'])};m=len(at)
        u=np.zeros(m,int);z0=u.copy();z1=u.copy();n0=u.copy();n1=u.copy();fixed=Counter()
        for z,r in enumerate(P['ids']):
            j=at.get(z)
            if j is not None:
                u[j],n0[j],n1[j],z0[j],z1[j]=self.paired(ph,P,j)
            else:
                step=f['ts'][z];key=None if step<0 else B.path_key(step,f['s0'][z] if step==0 else f['s1'][z])
                o,arr=f['op'][z],f['arr'][z];path=self.path(r,ph,None,f['ep'][z],o,arr)
                if key is not None:path=self.extra(r,ph,key,o,arr,path)
                fixed.update(steps=path[1],both=int(path[0]==3),timely=int(bool(path[0]&1)),intact=int(bool(path[0]&2)),tasks=1)
        return dict(u=u,z0=z0,z1=z1,n0=n0,n1=n1,fixed=dict(fixed))
