from pathlib import Path
import sys,csv
E=Path(__file__).resolve().parent;ROOT=E.parents[2];sys.path[:0]=[str(E.parent/'consequential_disagreement_v366'),str(ROOT/'src')]
import common366 as p
from common366 import B,np,torch,log,io,read,save,rd,HIST,V,whole,slates,draw,gzip,time,traceback,Counter,ProcessPoolExecutor
from arena366 import Arena as Old
import rfl_contestable_incumbent_v367 as nn
C=read(E/'contract.json');R=E/'run1';K=C['histories'];N=C['candidates'];PH=list(C['n'])
AB=p.R/'report'/'confirmations.csv'
def archives(i):
    with AB.open(encoding='utf-8-sig',newline='') as f:
        return {(int(r['bout']),r['k']):int(r['retained']) for r in csv.DictReader(f) if int(r['source'])==i and (r['method'],r['rule'],r['when'])==('prior','forecast','n18')}
def rng(i,b,k,ph):
    return np.random.default_rng(np.random.SeedSequence([C['lottery'],i,b,PH.index(ph),K.index(k)]))
def pack(a):return np.packbits(a,axis=1,bitorder='little')
def Wset(H):return np.concatenate((H['W'][None],H['Ws']))
class Arena(Old):
    def __init__(self,i,stream):
        B.p.Study.__init__(self,i,io.StringIO())
        self.f=stream;self.seed=C['arena_seed']+i;s=self.s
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
        self.mnet=p.Consequence();self.mnet.load_state_dict(torch.load(p.FIT/f'{i}.pt',weights_only=True,map_location='cpu'));self.mnet.eval()
        log(self.f,'origin',i=i,seed=self.seed,world=s.world)
    def roots_for(self,ph,b):
        n=C['n'][ph]//6;s=self.s;two=[]
        for side in (0,1):
            bags=[s.arena.allocate(C['starts'][ph]+side*100000+h*C['stride']+b*n,n,z) for h,z in enumerate(C['zones'])]
            ids=[r for row in zip(*bags) for r in row]
            s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*(2*PH.index(ph)+side)+997*b,len(ids)),strict=True))
            if side:
                for r in ids:s.arena.specs[r]=B.legacy_tight(s.arena.specs[r])
            two.append(ids)
        return [r for pair in zip(*two) for r in pair]
    def free(self,P):
        for r in P['ids']:
            self.s.arena.specs.pop(r);self.s.modes.pop(r)
    def frame(self,ph,b,t,H,s):
        ids=self.roots_for(ph,b);mem=self.start_at(t)
        f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=B.influence(phi,s['phi'],mem.P))
        _,_,full,di=B.alternatives(self.head,row);h,l=self.counterexample_prior.read(B.design(d,pre,full))
        orig=pre>0;ok=di==0;x=d[:,:36].astype('f');m,mu=self.mnet.forecast(x)
        mats={};sizes={}
        for k,Hk in H.items():
            vv=np.vstack((Hk['W']@V,Hk['vec']))
            mats[k]=orig[:,None]^(ok[:,None]&((l@V)[:,None]+h@vv.T>0));sizes[k]=np.r_[0,Hk['mask'].sum(1)]
        roots=[ids[z] for z in f['at']]
        np.savez_compressed(R/f'{self.i}_{b}_{ph}.npz',root=roots,h=h,l=l,ok=ok,orig=orig,goal=gs,x=x,mu=mu,
            **{k:pack(v) for k,v in mats.items()})
        log(self.f,'pre',ph=ph,bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),full=full.tolist())
        return dict(ids=ids,f=f,a=a,goal=np.asarray(gs),ok=ok,orig=orig,roots=roots,M=mats,sizes=sizes,mu=mu,h=h,l=l)
def collective(P,W):
    return {k:np.column_stack([nn.action(P,a) for a in w]) for k,w in W.items()}
def score(M,paired,u):
    return {k:((v[paired].astype(int)-v[paired,[0]][:,None].astype(int)).T@u).tolist() for k,v in M.items()}
