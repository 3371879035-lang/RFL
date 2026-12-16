import sys,gzip,json,time,hashlib
from pathlib import Path
from collections import Counter
import numpy as np,torch
E=Path(__file__).resolve().parent;P=E.parent;R=E/'run1'
sys.path.insert(0,str(P))
import run338 as par
from rfl_practiced_conditions_v338 import Reader,Plan
v,read,save=par.v,par.read,par.save;C=read(E/'contract.json')
def catalog(i):
    rules={};beg={};final={};kept={}
    with gzip.open(P/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for raw in f:
            e=json.loads(raw);ev=e['event'];m=e.get('arm')
            if ev=='hypotheses':
                beg[m]=e['parent'];rules.update({q['id']:q for q in e['rules']})
            if ev=='inherit':
                final[m]=e['kept']
                if e['winner']=='condition':
                    rid=e['kept']['rules'][-1];kept[m,rid]=(e['cycle'],beg[m],e['kept'])
            if ev=='checkpoint' and e['cycle']==6:break
    return rules,[dict(i=i,m=m,rid=rid,adopted=ep,old=before,old_h=after,now=final[m],rule=rules[rid]) for (m,rid),(ep,before,after) in kept.items() if rid not in final[m]['rules']]
class All:
    def __init__(self,parent,h):self.parent,self.h=parent,h
    def choose(self,x,a,binary=False):
        j,s=self.parent.choose(x,a);h=self.h
        if a[j]==h['src'] and h['dst'] in a:j=a.index(h['dst'])
        return j,s
class Retest(par.Study):
    def __init__(self,i,rules,entries):
        super().__init__(i);self.seed=C['seed']+i
        self.arena=v.ChangingArena(self.seed);self.arena.set_world(self.world);self.bank={};self.modes={}
        for j,(name,(off,n)) in enumerate(C['banks'].items()):
            g=[self.arena.allocate(off+C['stride']*l,n,z) for l,z in enumerate(C['zones'])]
            rs=[g[l][b] for b in range(n) for l in range(3)];self.bank[name]=rs
            self.modes.update(zip(rs,par.old.old.prev.slots(self.seed*53+137*j,len(rs)),strict=True))
        def load(o):
            key=o['base']
            if key not in self.readers:
                import copy
                n=copy.deepcopy(self.nets['end']);n.load_state_dict(torch.load(P/'run1'/f'{i}_{key}.pt',weights_only=True,map_location='cpu'))
                self.readers[key]=Reader(n)
            return Plan(self.readers,self.mu,self.sd,key,[rules[j] for j in o['rules']])
        self.pset={}
        for j,e in enumerate(entries):
            before=load(e['old']);after=load(e['old_h']);now=load(e['now']);h=e['rule']
            self.pset[j]=dict(old=before,old_h=after,now=now,now_h=now.plus(h),any=All(now,h))
        self.ents=entries
    def execute(self):
        self.emit('origin',i=self.i,seed=self.seed,banks=self.bank,entries=self.ents);kept={}
        for j,p in self.pset.items():
            vs={'draft':[],'current':[]};cost=Counter()
            for r in self.bank['trial']:
                for name,role in (('now','current'),('now_h','draft')):
                    q,_=self.actual(r,p[name],'trial',name,k=j);vs[role].append(q['result']);cost[role]+=len(q['trace'])
            decision=v.select({a:tuple(b) for a,b in vs.items()},dict(cost),('draft','current'));kept[j]=decision['role']
            self.emit('retain',j=j,verdict=decision)
        for r in self.bank['held']:
            self.play(r,'anchor','held')
            for j,p in self.pset.items():
                rows={m:self.actual(r,pol,'held',m,k=j)[0] for m,pol in p.items()}
                name='now_h' if kept[j]=='draft' else 'now';q,_=self.actual(r,p[name],'held','selected',k=j)
                assert rows[name]['trace']==q['trace']
        self.emit('end',counts=self.count,kept=kept);return dict(counts=self.count,kept=kept)
def main():
    torch.set_num_threads(1);R.mkdir();assert read(P/'run1'/'exit.json')['complete']
    item={i:catalog(i) for i in par.C['sources']};total=sum(len(r[1]) for r in item.values());sources=[i for i,v in item.items() if v[1]]
    projected=total*(2*192+6*576)+len(sources)*576;assert projected<=C['budget']['max_episodes']
    pins=[Path(__file__),E/'contract.json',P/'run338.py',P/'contract.json',P/'run1'/'exit.json',*(P/'run1'/f'{i}.jsonl.gz' for i in item),
          *(P/'run1'/f"{i}_{e[key]['base']}.pt" for i,(rules,ent) in item.items() for e in ent for key in ('old','now') if e[key]['base']!='old_end')]
    save(R/'start.json',dict(utc=par.utc(),contract=C,eligible={i:r[1] for i,r in item.items()},projected=projected,pins={str(p.relative_to(par.ROOT)):v.digest(p) for p in pins}))
    ok=False;cnt=Counter();done=[];t=time.monotonic()
    try:
        for i in sources:
            with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f:
                s=Retest(i,*item[i]);s.log=f;out=s.execute()
            save(R/f'{i}.json',out);cnt.update(out['counts']);done.append(i)
        assert cnt['episodes']==projected and cnt['steps']<=C['budget']['max_steps'];ok=True
    finally:save(R/'exit.json',dict(complete=ok,sources=done,entries=total,counts=cnt,seconds=time.monotonic()-t,utc=par.utc()))
if __name__=='__main__':main()
