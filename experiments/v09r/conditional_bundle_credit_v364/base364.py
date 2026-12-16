from pathlib import Path
import sys
E=Path(__file__).resolve().parent;ROOT=E.parents[2];sys.path.insert(0,str(E.parent/'practice_transfer_credit_v362'))
import base362 as back
sys.path.insert(0,str(E.parent/'conditional_lesson_recipient_v363'))
import base363 as last
from base362 import (prev361,prev359,prev,p,old,ancestor,v353,v355,v356,v357,v358,read,save,log,load,legacy_tight,
    path_key,utility,Challenger,ProposalHead,Calibrator,Learner,Ranker,Memory,DIM,Scope,influence,np,torch,
    alternatives,design,label,soft,groups,equal_count,adapt,setup_cpu,pin,models,state,io,gzip,time,traceback,Counter,ProcessPoolExecutor)
from rfl_practice_transfer_credit_v362 import features,rank
from rfl_conditional_lesson_recipient_v363 import V,context,evidence,history,decomp,rotate,tensor,ScopeGate,joint,predict
C=read(E/'contract.json');R=E/'run1';D=R/'material';FIT=R/'fit';EV=R/'evaluation'
class Base(prev361.Study):
    def __init__(self,i,stream,head,prior):
        p.Study.__init__(self,i,io.StringIO())
        self.f=stream
        self.seed=C['seed']+i
        s=self.s
        s.seed=self.seed
        s.arena=old.v.ChangingArena(self.seed)
        s.arena.set_world(s.world)
        s.modes={}
        self.ids={}
        for j,(ph,(start,n)) in enumerate(C['banks'].items()):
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
