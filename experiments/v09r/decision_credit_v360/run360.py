import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import io,gzip,time,sys,traceback
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;ROOT=E.parents[2]
sys.path[:0]=[str(E.parent/'experience_scope_v359'),str(ROOT/'src')]
import run359 as prev359
from run359 import (prev,p,old,ancestor,v353,v355,v356,v357,v358,read,save,log,load,legacy_tight,
    path_key,utility,Challenger,ProposalHead,Calibrator,Learner,Ranker,Memory,DIM,matched,influence,np,torch)
from rfl_experience_scope_v359 import Scope
from rfl_decision_credit_v360 import ORDER,train,choose
C=read(E/'contract.json');R=E/'run1'
def prepare(i):
    head=Scope(0)
    head.load_state_dict(torch.load(prev359.R/f'{i}_scope.pt',weights_only=True,map_location='cpu'));head.eval()
    with np.load(prev359.R/f'{i}_archive.npz') as f:
        rows=[{k:f[f'{j}_{k}'] for k in ('x','u','e','z','pre','b','y')} for j in range(48)]
    gates,stats=train(head,rows,C['gate_ridge'])
    np.savez_compressed(R/f'{i}_gates.npz',**gates)
    save(R/f'{i}_fit.json',dict(source=i,scope_fit_excluded_this_source=True,**stats))
    return head,gates

class Study(prev359.Study):
    def __init__(self,i,stream,head,gates):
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
        self.head=head;self.gates=gates
        with np.load(prev.R/f'{i}_acquisition.npz') as f:self.acq=f['D4'].copy()
        self.rng=np.random.default_rng(self.seed*83+11)
        log(self.f,'origin',i=i,world=s.world,seed=self.seed)
    def apply(self,ph,ids,mem,s,b,t,chosen=None):
        f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem)
        row=dict(z=d,x=s['x'],pre=pre,u=s['u'],e=s['e'],b=influence(phi,s['phi'],mem.P))
        margin,send,di,v=choose(self.head,self.gates,row)
        perm=self.rng.permutation(len(a))
        if ph=='blind':
            send.update(matched(co,gs,send['Z'],send['H'],{k+'M':margin[k] for k in ('D','Y','S','F','Z')},perm))
        log(self.f,'app_seal',ph=ph,bout=b,anchor=t,ids=[ids[j] for j in f['at']],**fields,pre=pre.tolist(),
            margins={k:v.tolist() for k,v in margin.items()},direction=di.tolist(),v={k:w.tolist() for k,w in v.items()},
            send={k:w.tolist() for k,w in send.items()},perm=perm.tolist(),retained=chosen)
        whom={v:j for j,v in enumerate(f['at'])};total=Counter();bill=Counter()
        for h,rid in enumerate(ids):
            st=f['ts'][h];S=None if st<0 else path_key(st,f['s0'][h] if st==0 else f['s1'][h])
            op,arr=f['op'][h],f['arr'][h];bg=self.path(rid,ph,None,f['ep'][h],op,arr);j=whom.get(h)
            if j is not None:
                assert S is None
                act=self.extra(rid,ph,(1,int(a[j])),op,arr,bg);y=utility(bg[0],act[0],f['g'][h])
                for k in ORDER:total[k]+=int(send[k][j])*int(y)
                bill.update(panel_pairs=1,panel_alt_steps=act[1])
            elif S is not None:self.extra(rid,ph,S,op,arr,bg)
        log(self.f,'panel_end',ph=ph,bout=b,sums=dict(total),bill=dict(bill))
        return total
    def run(self):
        bags={s:[r for row in zip(self.ids[s+'_near'],self.ids[s+'_tight']) for r in row] for s in ('buy','try','blind')}
        for b,t in enumerate(C['origins']):
            ids={k:v[b*C[k+'_per_bout']:(b+1)*C[k+'_per_bout']] for k,v in bags.items()}
            mem=self.start_at(t);s=self.buy(ids['buy'],mem,b,t)
            sums=self.apply('try',ids['try'],mem,s,b,t)
            chosen={k:max(arms,key=lambda a:sums[a]) for k,arms in [('all',ORDER),('H_or_Z',('Z','H'))]}
            log(self.f,'retain',bout=b,chosen=chosen,try_scores=dict(sums))
            self.apply('blind',ids['blind'],mem,s,b,t,chosen)
        end=dict(i=self.i,world=self.s.world,cost=self.cost);log(self.f,'end',**end);return end
def work(i):
    try:
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        head,gates=prepare(i)
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:end=Study(i,f,head,gates).run()
        save(R/f'{i}.json',end);print('done',i,end['cost'],flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(prev359.R/'exit.json')['complete'];R.mkdir()
    files=[Path(__file__),E/'MODEL.md',E/'contract.json',ROOT/'src/rfl_decision_credit_v360/__init__.py',
        prev359.E/'run359.py',prev359.R/'start.json',prev359.R/'exit.json',ROOT/'src/rfl_experience_scope_v359/__init__.py',
        *(prev359.R/f'{i}_archive.npz' for i in C['sources']),*(prev359.R/f'{i}_scope.pt' for i in C['sources'])]
    save(R/'start.json',dict(utc=old.m.utc(),pins={z.relative_to(ROOT).as_posix():old.v.digest(z) for z in files}))
    st=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cost=Counter()
        for i in done:cost.update(read(R/f'{i}.json')['cost'])
        ok=ok and done==C['sources'] and cost['episodes']<=C['max_episodes'] and cost['steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cost,seconds=time.monotonic()-st,utc=old.m.utc()))
    assert ok
if __name__=='__main__':main()
