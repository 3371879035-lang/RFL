import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import io,gzip,json,sys,time,traceback
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;ROOT=E.parents[2]
sys.path[:0]=[str(E.parent/'challenging_consensus_v361b'),str(ROOT/'src')]
import run361b as prev361
from run361b import (prev359,prev,p,old,ancestor,v353,v355,v356,v357,v358,read,save,log,load,legacy_tight,
    path_key,utility,Challenger,ProposalHead,Calibrator,Learner,Ranker,Memory,DIM,Scope,influence,np,torch,
    alternatives,design,label,soft,groups,flips,equal_count,adapt)
from rfl_challenging_consensus_v361 import Prior
C=read(E/'contract.json');R=E/'run1';RE=R/'receiver';TE=R/'teaching';EV=R/'evaluation'
def models(i):
    sc=Scope(0);sc.load_state_dict(torch.load(prev359.R/f'{i}_scope.pt',weights_only=True,map_location='cpu'))
    pr=Prior(0);pr.load_state_dict(torch.load(prev361.R/f'{i}_prior.pt',weights_only=True,map_location='cpu'))
    return sc.eval(),pr.eval()
def state(i,t):
    m=Memory(69,3)  # inherited action-state ridge, separate from the posterior correction
    if t:
        with np.load(v358.R/f'{i}_{t}.npz') as d:m.theta=d['actionL'].copy();m.P=d['actionL_inverse'].copy()
    return m
class Base(prev361.Study):
    def __init__(self,i,stream,head,prior,receiver=False):
        p.Study.__init__(self,i,io.StringIO())
        self.f=stream
        self.seed=C['receiver_seed' if receiver else 'seed']+i
        s=self.s
        s.seed=self.seed
        s.arena=old.v.ChangingArena(self.seed)
        s.arena.set_world(s.world)
        s.modes={}
        self.ids={}
        for j,(ph,(start,n)) in enumerate(C['receiver_banks' if receiver else 'banks'].items()):
            bags=[s.arena.allocate(start+h*C['stride'],n,z) for h,z in enumerate(C['zones'])]
            ids=self.ids[ph]=[r for row in zip(*bags) for r in row]
            s.modes.update(zip(ids,old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*j,len(ids)),strict=True))
            if ph.endswith('_tight'):
                for r in ids:
                    s.arena.specs[r]=legacy_tight(s.arena.specs[r])
        for a in ('N','W'):
            load(self.proposers[a].net,p.R/f'{i}_actor_{a}.npz')
        load(self.timers['A'].net,p.R/f'{i}_A_4608.npz')
        self.prior350=Challenger(self.seed,old.C['lr'])
        load(self.prior350.net,old.R/f'{i}_A_{old.LAST}.npz')
        self.kept349=read(p.R/f'{i}.json')['keep']['A']
        self.priors={'A':ProposalHead(self.seed,v353.C['lr'])}
        load(self.priors['A'].net,v353.R/f'{i}_A_{v353.LAST}.npz')
        self.calibrators={'F':Calibrator(self.seed,ancestor.C['lr'])}
        load(self.calibrators['F'].net,ancestor.R/f'{i}_F_{ancestor.LAST}.npz')
        self.inc=Learner(self.seed,ancestor.C['lr'])
        self.chal=Learner(self.seed,ancestor.C['lr'])
        load(self.inc.net,v355.R/f'{i}_U_{v355.LAST}.npz')
        load(self.chal.net,v356.R/f'{i}_G_{v356.LAST}.npz')
        self.fr=Ranker(v357.C['rank_lr'],v357.C['prior_precision'])
        load(self.fr.net,v357.R/f'{i}_T_{v357.LAST}.npz')
        self.hist=Calibrator(self.seed,v357.C['gate_lr'])
        load(self.hist.net,v357.R/f'{i}_gate_{v357.LAST}.npz')
        self.head=head;self.counterexample_prior=prior;self.screen=0
        with np.load(prev.R/f'{i}_acquisition.npz') as f:self.acq=f['D4'].copy()
        self.rng=np.random.default_rng(self.seed*83+11)
        self.grp=np.random.default_rng(self.seed*89+17)
        self.uniform=np.random.default_rng(self.seed*97+23)
        log(self.f,'origin',i=i,world=s.world,seed=self.seed)

    def ids_for(self,phase):
        return [x for row in zip(self.ids[phase+'_near'],self.ids[phase+'_tight']) for x in row]
def setup_cpu():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def pin(files):return {p.relative_to(ROOT).as_posix():old.v.digest(p) for p in files}
