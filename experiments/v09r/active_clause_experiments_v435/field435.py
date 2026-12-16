from env435 import *
from decide435 import Model,nominations,BRANCH
from concurrent.futures import ProcessPoolExecutor
import argparse
def coin(meta):
 key='%s:%s:%s:%s:public435'%(meta['i'],meta['k'],meta['w'],meta['h']);return int.from_bytes(hashlib.blake2s(key.encode(),digest_size=4).digest(),'little')%4
def worker(i):
 out=HOME/'field';fit=rd(HOME/'fit'/'done.json');paths=[HOME/'fit'/v['file'] for v in fit['selected']];assert [digest(p) for p in paths]==[v['sha'] for v in fit['selected']];m=Model(paths);stats=Counter();t0=time.monotonic();p=out/f'chronology_{i}.jsonl.gz'
 with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as f:
  def note(kind,payload,flush=False):
   f.write(encode([kind,payload])+'\n')
   if flush:f.flush()
  note('fixed_heads',[v['sha'] for v in fit['selected']])
  for mt,j in cases(i,'blind',out,stats):
   w,plan=m.propose(mt['x'],coin(mt));du=plan['uniform'];ds=plan['chosen'];prior=plan['ordinary_first']
   note('failure_and_two_ties',dict(meta=mt,ties=[j.raw(t) for t in (0,1)]));note('before_diagnostic',plan,True)
   z={a:j.trial(8,a) for a in sorted({ds,du})};cc={v:j.confirm(8,v) for v in sorted({prior,3})}
   note('diagnostic_execution',dict(raw=j.raw(8),z=z,c=cc))
   ns=nominations(m,w,plan,z,cc);pros={a:dict(nom=b,after=m.judge(wa) if wa is not None else None) for a,(wa,b) in ns.items()};note('proposed_whole_before_fresh_practice',pros,True)
   rc={v:j.confirm(9,v) for _,v in sorted(set((0,v) for _,v in ns.values()))};note('whole_practice',dict(raw=j.raw(9),c=rc));act={}
   for a,(wa,v) in ns.items():
    act[a]=m.finish(wa,v,rc[v]) if wa is not None else dict(final=None,act=3 if nn(cc[3])+nn(rc[3])>0 else 0)
    masks=EDGES[ds] if a in ('active','terminal','masked') else EDGES[du] if a=='uniform' else (0,prior if a=='ordinary' else 3)
    act[a]['steps']=[j.cost(8,masks),j.cost(9,(0,v))]
   note('final_decisions_before_holdout',act,True)
   for t in range(24,56):
    zz,cs=j.factorial(t);note('independent_check',dict(raw=j.raw(t),z=zz,c=cs))
   note('end_case',mt['root'])
 r=dict(i=i,stats=stats,sha=digest(p),seconds=time.monotonic()-t0);wr(out/f'exit_{i}.json',r);return r
if __name__=='__main__':
 pa=argparse.ArgumentParser();pa.add_argument('--wait',action='store_true');a=pa.parse_args()
 while a.wait and not (HOME/'fit'/'done.json').exists():time.sleep(3)
 o=HOME/'field';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(protocol=digest(HOME/'PROTOCOL.md'),starts=STARTS,seed=SEED,trained=digest(HOME/'fit'/'done.json'),code={n:digest(HOME/n) for n in ('field435.py','env435.py','decide435.py')},workers=8))
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(worker,range(8)))
 wr(o/'done.json',dict(complete=True,workers=rs));print([(r['i'],r['stats']['eligible']) for r in rs],flush=True)

