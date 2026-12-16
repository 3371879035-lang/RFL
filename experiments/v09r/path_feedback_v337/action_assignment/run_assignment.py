"""New prospective panels and held paths, one alternative fit on exactly the old physical practices."""
import sys,json,gzip,hashlib,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path.insert(0,str(P))
import run337 as mainrun
from assignment import labels,terms
from rfl_path_feedback_v337 import inputs,joint_nll,subset
import torch,numpy as np
rd,save,utc,v=mainrun.read,mainrun.save,mainrun.utc,mainrun.v
C=rd(HERE/'contract.json');R=HERE/'run1';BASE=P/'run1'
def fit(i,model,olddata,own,opt):
    # Consume only the practice receipts in chronological order. Stop at the last update, before any retention/held data.
    records={};stats=[];used=set()
    with gzip.open(BASE/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for raw in f:
            e=json.loads(raw)
            if e['event']=='receipt':
                rec=e['record'];assert rec['r'] not in records;records[rec['r']]=rec
            if e['event']!='update':continue
            keys=list(records);mp={r:j for j,r in enumerate(keys)}
            rows=[records[r] for r in keys];xy=inputs(rows);lab=labels(rows,14);blk=[]
            for aa,bb in e['schedule']:
                od=subset(olddata,[own[j] for j in aa]);ids=[mp[r] for r in bb];used.update(bb)
                x,a=(q[ids] for q in xy);tg=[q[ids] for q in lab]
                n=len(aa);pi,tr=model(torch.cat((od[0],x)),torch.cat((od[1],a)))
                o=joint_nll(pi[:n],tr[:n],*od[2:])
                common,extra,assign,y,t=terms(pi[n:],tr[n:],*tg)
                assert torch.allclose(common+extra+assign,t,atol=2.e-5) and torch.min(torch.stack((common,extra,assign)))>-1.e-5
                l=(o.sum()+common.sum()+assign.sum())/(len(aa)+len(bb))
                opt.zero_grad(set_to_none=True);l.backward();opt.step()
                blk.append([float(w.detach().mean()) for w in (o,common,extra,assign,y,t,l)])
            stats.append(dict(k=e['k'],steps=len(blk),mean=np.mean(blk,axis=0).tolist(),seen_roots=len(rows)))
            if e['k']==12:break
    assert len(records)==96 and sum(q['steps'] for q in stats)==144
    return dict(columns=['old_end','common_end','omitted_common_time','assignment','new_end','new_full_time','actual_objective'],blocks=stats,seen=len(records),sampled_unique=len(used))
class Study(mainrun.Experiment):
    def __init__(self,i):
        super().__init__(i,rd(BASE/'archive.json'))
        self.seed=C['seed']+i;self.arena=v.ChangingArena(self.seed);self.arena.set_world(self.world);self.bank={};self.modes={}
        for j,(k,(off,n)) in enumerate(C['banks'].items()):
            g=[self.arena.allocate(off+C['stride']*l,n,z) for l,z in enumerate(C['zones'])]
            roots=[g[l][h] for h in range(n) for l in range(3)];self.bank[k]=roots
            self.modes.update(zip(roots,mainrun.old.prev.slots(self.seed*53+137*j,len(roots)),strict=True))
        info=rd(BASE/f'{i}.json');self.old_inst=info['kept']['path']
        # End and full time are the exact trained checkpoints, not re-fit. Use the spare identically warmed third head for the relative fit.
        for m in ('end','path'):
            net=self.nets[m];net.load_state_dict(torch.load(BASE/f'{i}_{m}.pt',weights_only=True,map_location='cpu'))
            assert mainrun.netsha(net)==info['hash'][m]
        n=self.nets['coarse'];assert mainrun.netsha(n)==rd(BASE/'warm.json')['final']
        self.models['relative']=mainrun.Policy(n);loc={j:l for l,j in enumerate(self.own)}
        self.fit_result=fit(i,n,self.old_data,loc,self.optim['coarse']);self.finalsha=mainrun.netsha(n)
        torch.save(n.state_dict(),R/f'{i}_relative.pt')
    def call(self,r,m,phase,tag='policy',label=None):
        nm='path' if self.old_inst=='draft' else 'incumbent'
        return self.run(r,nm if m=='anchor' else m,phase,tag,label=m if label is None else label)
    def execute(self):
        self.emit('origin',i=self.i,world=self.world,seed=self.seed,anchor=self.old_inst,fit=self.fit_result,sha=self.finalsha,banks=self.bank)
        profiles={'current':[],'draft':[]};cost=Counter()
        for r in self.bank['panel']:
            for m,key in (('anchor','current'),('relative','draft')):
                q=self.call(r,m,'panel');profiles[key].append(q['result']);cost[key]+=len(q['trace'])
        verdict=v.select({k:tuple(v0) for k,v0 in profiles.items()},dict(cost),('draft','current'))
        self.emit('retain',verdict=verdict)
        for r in self.bank['held']:
            raw={m:self.call(r,m,'held') for m in C['arms']}
            src='relative' if verdict['role']=='draft' else 'anchor';q=self.call(r,src,'held','installed',label='relative')
            assert q['trace']==raw[src]['trace']
        summary=dict(i=self.i,seed=self.seed,anchor=self.old_inst,kept=verdict['role'],counts=self.count,relative=self.finalsha)
        self.emit('end',**summary);return summary
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f:
            s=Study(i);s.log=f;o=s.execute()
        save(R/f'{i}.json',o);print('finished',i,flush=True)
    except Exception:
        (R/f'{i}_error.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def run():
    R.mkdir();assert rd(P/'results.json')['raw_checked'] and rd(BASE/'exit.json')['complete']
    pins=[HERE/'contract.json',HERE/'MODEL.md',HERE/'assignment.py',Path(__file__),P/'run337.py',P/'results.json',P/'contrast_diagnostic.json',BASE/'start.json',BASE/'exit.json',BASE/'archive.json',BASE/'scale.npz',BASE/'warm.json',BASE/'warm.pt',
          *(BASE/(str(i)+s) for i in C['sources'] for s in ('.jsonl.gz','.json','_end.pt','_path.pt'))]
    save(R/'start.json',dict(utc=utc(),contract=C,pins={p.relative_to(mainrun.REPO).as_posix():v.digest(p) for p in pins}))
    ok=False;t=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=C['budget']['parallel']) as pool:list(pool.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').is_file()];counts=Counter()
        for i in done:counts.update(rd(R/f'{i}.json')['counts'])
        complete=ok and len(done)==8 and counts['episodes']==C['budget']['max_rollouts'] and counts['steps']<=C['budget']['max_steps']
        save(R/'exit.json',dict(complete=complete,done=done,counts=counts,seconds=time.monotonic()-t,utc=utc()))
        if ok:assert complete
if __name__=='__main__':run()
