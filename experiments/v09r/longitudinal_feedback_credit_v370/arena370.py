from pathlib import Path
import sys,csv
E=Path(__file__).resolve().parent;ROOT=E.parents[2];sys.path[:0]=[str(E.parent/'prequential_scope_inquiry_v369'),str(ROOT/'src')]
import arena369 as prev
from arena369 import prior,B,np,torch,log,io,read,save,rd,HIST,V,gzip,time,traceback,Counter
import rfl_longitudinal_feedback_v370 as model
C=read(E/'contract.json');R=E/'run1';K=C['histories'];METHOD=C['methods'];TYPES=['portfolio','joint','factor','wave','reset','newJ','newF','newW'];LABEL=['I']+[m+'/'+name for m in METHOD for name in TYPES]
def ballots(P,i,b,k):
    gen=np.random.default_rng(np.random.SeedSequence([C['lottery'],i,b,K.index(k)]));eligible=gen.permutation(np.flatnonzero(P['ok']))
    n=C['questions'];assert len(eligible)>=n;return np.array_split(eligible,n),gen.random(n)
def extend(x,new):
    return {k:np.concatenate([v,new[k]],axis=0) for k,v in x.items()}
class Arena(prior.old.Old):
    def __init__(self,i,stream):
        B.p.Study.__init__(self,i,io.StringIO())
        self.f=stream;self.seed=C['seed']+i;s=self.s
        s.seed=self.seed;s.arena=B.old.v.ChangingArena(self.seed);s.arena.set_world(s.world);s.modes={};self.ids={}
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
    def frame(self,ph,b):
        s=self.s;n=C['phases'][ph]//6;two=[]
        for side in (0,1):
            bags=[s.arena.allocate(C['starts'][ph]+side*C['side']+z*C['stride']+b*n,n,reg) for z,reg in enumerate(C['zones'])]
            ids=[r for tri in zip(*bags) for r in tri];s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*(2*list(C['phases']).index(ph)+side)+997*b,len(ids)),strict=True))
            if side:
                for r in ids:s.arena.specs[r]=B.legacy_tight(s.arena.specs[r])
            two.append(ids)
        ids=[r for row in zip(*two) for r in row];t=C['anchor'];mem=self.start_at(t);f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem)
        s0=self.support;row=dict(z=d,x=s0['x'],pre=pre,u=s0['u'],e=s0['e'],b=B.influence(phi,s0['phi'],mem.P))
        _,_,full,di=B.alternatives(self.head,row);h,l=self.counterexample_prior.read(B.design(d,pre,full));orig=pre>0;ok=di==0
        roots=[ids[j] for j in f['at']];a0=np.asarray(roots)
        log(self.f,'pre',ph=ph,bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),full=full.tolist())
        np.savez_compressed(R/f'{self.i}_{b}_{ph}_frame.npz',root=roots,h=h,l=l,ok=ok,orig=orig,goal=gs)
        feat=np.column_stack((np.ones(len(h)),(h[:,1:]-self.H['center'])/self.H['radius']))
        return dict(ids=ids,roots=roots,f=f,a=a,ok=ok,orig=orig,goal=np.asarray(gs),h=h,l=l,feat=feat,base={k:l+h@self.H[k][0] for k in K})
    def public_panel_plan(self,P):return P['ok'].copy()
    def free(self,P):
        for r in P['ids']:self.s.arena.specs.pop(r);self.s.modes.pop(r)
