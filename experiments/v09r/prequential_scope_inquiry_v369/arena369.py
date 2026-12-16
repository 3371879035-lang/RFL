from pathlib import Path
import sys,csv
E=Path(__file__).resolve().parent;ROOT=E.parents[2];PRE=E.parent/'conditional_scope_practice_v368';sys.path[:0]=[str(PRE),str(ROOT/'src')]
import run368 as prior
from run368 import B,np,torch,log,io,read,save,rd,HIST,V,gzip,time,traceback,Counter,ProcessPoolExecutor,layer
import rfl_prequential_scope_v369 as nn
from scipy.special import softmax
C=read(E/'contract.json');R=E/'run1';K=C['histories'];METHOD=C['methods'];LAST=prior.R
TYPES=['post12','post24','post48','step640','cold48','flat48','wrong48','residual48','refit48']
LABEL=['I','broad','conditional','equal']+[m+'/'+ty for m in METHOD for ty in TYPES]
def original(i,b):
    A=rd(prior.P0/f'{i}_{b}_discover.npz');file=prior.P0/'report'/'learning_receipts.csv'
    with file.open(encoding='utf-8-sig',newline='') as f:rows=[x for x in csv.DictReader(f) if x['source']==str(i) and x['bout']==str(b)]
    root={int(r):j for j,r in enumerate(A['root'])};oldset={}
    for k in K:
        rr=[r for r in rows if r['k']==k];assert len(rr)==36
        js=[root[int(r['root'])] for r in rr]
        oldset[k]=dict(h=A['h'][js],l=A['l'][js],orig=A['orig'][js],goal=A['goal'][js],u=np.array([int(r['u']) for r in rr]),w=np.array([1/(float(r['selected_q'])*int(r['slate'])) for r in rr]),roots=A['root'][js])
    return nn.thresholds(A['h'][A['ok']]),oldset
def ballot(P,i,b,k):
    rng=np.random.default_rng(np.random.SeedSequence([C['lottery'],i,b,K.index(k)]))
    ix=rng.permutation(np.flatnonzero(P['ok']));n=C['n'];assert len(ix)>=n
    groups=np.array_split(ix,n);coins=rng.random(n);wrong=nn.wrong_book(P['orig'],P['goal'],P['ok'],rng)
    return groups,coins,wrong
def policies(P,H,k,fits):
    ps=P['experts'][k];a=P['assign'];f=P['features'];out=[ps[:,n] for n in range(3)]+[ps.mean(1)]
    for method in METHOD:
        d=fits[k,method]
        for typ in TYPES:
            if typ=='refit48':p=softmax(P['l']+P['h']@d[typ],axis=1)
            elif typ=='residual48':
                p0=nn.forecast(a,ps,d['post24'])[0];p=nn.revise(f,p0,d[typ])
            elif typ=='flat48':p=np.einsum('e,iey->iy',d[typ],ps)
            else:p=nn.forecast(a,ps,d[typ])[0]
            out.append(p)
    prob=np.stack(out,axis=1);actions=P['orig'][:,None]^(P['ok'][:,None]&(prob[:,:,2]>prob[:,:,0]))
    return prob,actions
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
    def frame(self,ph,b,H):
        s=self.s;n=C['phases'][ph]//6;two=[]
        for side in (0,1):
            bags=[s.arena.allocate(C['starts'][ph]+side*100000+z*C['stride']+b*n,n,reg) for z,reg in enumerate(C['zones'])]
            ids=[r for tri in zip(*bags) for r in tri];s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*(2*list(C['phases']).index(ph)+side)+997*b,len(ids)),strict=True))
            if side:
                for r in ids:s.arena.specs[r]=B.legacy_tight(s.arena.specs[r])
            two.append(ids)
        ids=[r for row in zip(*two) for r in row];t=prior.old.C['origins'][b];mem=self.start_at(t);f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem)
        s0=rd(HIST/f'{self.i}_{b}_support.npz');row=dict(z=d,x=s0['x'],pre=pre,u=s0['u'],e=s0['e'],b=B.influence(phi,s0['phi'],mem.P))
        _,_,full,di=B.alternatives(self.head,row);h,l=self.counterexample_prior.read(B.design(d,pre,full));orig=pre>0;ok=di==0
        roots=[ids[j] for j in f['at']];a0=np.asarray(roots)
        log(self.f,'pre',ph=ph,bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),full=full.tolist())
        np.savez_compressed(R/f'{self.i}_{b}_{ph}_frame.npz',root=a0,h=h,l=l,ok=ok,orig=orig,goal=gs)
        return dict(ids=ids,roots=roots,f=f,a=a,ok=ok,orig=orig,goal=np.asarray(gs),h=h,l=l)
    def materials(self,ph,b,H,th):
        P=self.frame(ph,b,H);P['assign']=nn.assignments(P['h'],th);P['features']=nn.feature(P['h'],H['center'],H['radius'])
        P['experts']={k:nn.experts(P['h'],P['l'],H[k]) for k in K};return P
    def public_panel_plan(self,P):
        return P['ok'].copy()
    def free(self,P):
        for r in P['ids']:self.s.arena.specs.pop(r);self.s.modes.pop(r)
