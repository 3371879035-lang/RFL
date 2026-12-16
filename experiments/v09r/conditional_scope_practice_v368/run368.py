from pathlib import Path
import sys,csv
E=Path(__file__).resolve().parent;ROOT=E.parents[2];PRE=E.parent/'contestable_incumbent_v367';sys.path[:0]=[str(PRE),str(ROOT/'src')]
import arena367 as old
from arena367 import B,np,torch,log,io,read,save,rd,HIST,V,gzip,time,traceback,Counter,ProcessPoolExecutor
import rfl_conditional_scope_v368 as layer
C=read(E/'contract.json');R=E/'run1';K=C['histories'];LABEL=C['candidates'];P0=old.R
def train_all():
    assert read(P0/'report'/'account.json')['complete']
    with (P0/'report'/'learning_receipts.csv').open(encoding='utf-8-sig',newline='') as f:receipts=list(csv.DictReader(f))
    rows=[]
    for i in C['sources']:
        for b in C['bouts']:
            A=rd(P0/f'{i}_{b}_discover.npz');WW=rd(P0/f'{i}_{b}_weights.npz');center,radius=layer.basis(A['h'][A['ok']]);root={r:j for j,r in enumerate(A['root'])}
            out=dict(center=center,radius=np.array(radius))
            for k in K:
                rr=[r for r in receipts if (r['source'],r['bout'],r['k'])==(str(i),str(b),k)];assert [int(r['t']) for r in rr]==list(range(1,37))
                j=[root[int(r['root'])] for r in rr];w=np.array([1/(float(r['selected_q'])*int(r['slate'])) for r in rr]);u=np.array([int(r['u']) for r in rr]);h=A['h'][j];l=A['l'][j]
                ws=[WW[k][0],WW[k][5]];wi=ws[0]
                for mode in LABEL[2:]:
                    W,coef,st=layer.learn(h,l,wi,A['orig'][j],A['goal'][j],u,w,center,radius,mode,C['read_ridge'])
                    inp=layer.features(A['h'],center,radius) if mode!='common36' else np.ones((len(A['h']),1))
                    err=float(abs(A['h']@W-A['h']@wi-inp@coef).max());assert err<1e-6
                    out[k+'_'+mode]=coef;ws.append(W);rows.append(dict(source=i,bout=b,k=k,mode=mode,n=len(j),radius=radius,compile_error=err,**st))
                out[k]=np.array(ws)
            np.savez(R/f'{i}_{b}_weights.npz',**out)
    save(R/'fit.json',dict(complete=True,rows=rows,actual_receipts_per_history=36))
class Study(old.Old):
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
        s=self.s;n=C['n'][ph]//6;two=[]
        for side in (0,1):
            bags=[s.arena.allocate(C['starts'][ph]+side*100000+z*C['stride']+b*n,n,reg) for z,reg in enumerate(C['zones'])]
            ids=[r for tri in zip(*bags) for r in tri];s.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(self.seed*53+137*(2*list(C['n']).index(ph)+side)+997*b,len(ids)),strict=True))
            if side:
                for r in ids:s.arena.specs[r]=B.legacy_tight(s.arena.specs[r])
            two.append(ids)
        ids=[r for row in zip(*two) for r in row];t=old.C['origins'][b];mem=self.start_at(t);f,a,q,phi,fields,gs,co,pre,d=self.get(ph,ids,False,mem)
        s0=rd(HIST/f'{self.i}_{b}_support.npz');row=dict(z=d,x=s0['x'],pre=pre,u=s0['u'],e=s0['e'],b=B.influence(phi,s0['phi'],mem.P))
        _,_,full,di=B.alternatives(self.head,row);h,l=self.counterexample_prior.read(B.design(d,pre,full));orig=pre>0;ok=di==0
        roots=[ids[j] for j in f['at']];M={k:orig[:,None]^(ok[:,None]&((l@V)[:,None]+h@(H[k]@V).T>0)) for k in K}
        np.savez_compressed(R/f'{self.i}_{b}_{ph}.npz',root=roots,h=h,l=l,orig=orig,ok=ok,goal=gs,**M)
        log(self.f,'pre',ph=ph,bout=b,anchor=t,ids=roots,**fields,pre=pre.tolist(),full=full.tolist())
        return dict(ids=ids,roots=roots,f=f,a=a,goal=gs,ok=ok,orig=orig,M=M)
    def run(self):
        plus=0
        for b in C['bouts']:
            H=rd(R/f'{self.i}_{b}_weights.npz');kept=None
            for ph in C['n']:
                P=self.frame(ph,b,H);log(self.f,'seal',ph=ph,bout=b,choices=kept);pair,u,ex=self.measure(ph,P);plus+=ex;scores=old.score(P['M'],pair,u)
                if ph=='test':kept={k:[int(v>0) for v in vv] for k,vv in scores.items()}
                log(self.f,'finished',ph=ph,bout=b,scores=scores,kept=kept)
                for r in P['ids']:self.s.arena.specs.pop(r);self.s.modes.pop(r)
        cc=dict(self.cost,prefix_only_steps=plus,physical_steps=self.cost['steps']+plus);log(self.f,'end',cost=cc);return cc
def work(i):
    try:
        B.setup_cpu()
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:cc=Study(i,f).run()
        save(R/f'{i}.json',cc)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    R.mkdir();start=time.monotonic();ok=False
    pins=B.pin([E/'MODEL.md',E/'contract.json',Path(__file__),ROOT/'src/rfl_conditional_scope_v368/__init__.py',ROOT/'src/rfl_contestable_incumbent_v367/__init__.py',PRE/'arena367.py',P0/'report'/'account.json',P0/'report'/'learning_receipts.csv',*[P0/f'{i}_{b}_{tag}.npz' for i in C['sources'] for b in C['bouts'] for tag in ('discover','weights')]])
    save(R/'start.json',dict(pins=pins,utc=B.old.m.utc()))
    try:
        B.setup_cpu();train_all();save(R/'freeze.json',dict(utc=B.old.m.utc(),pins=B.pin(list(R.glob('*_weights.npz')))))
        with ProcessPoolExecutor(max_workers=8) as ex:list(ex.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cc=Counter()
        for i in done:cc.update(read(R/f'{i}.json'))
        ok=ok and len(done)==8 and cc['episodes']<=C['max_finished'] and cc['physical_steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cc,seconds=time.monotonic()-start,utc=B.old.m.utc()))
    assert ok
if __name__=='__main__':main()
