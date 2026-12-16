"""Post-hoc localization on already sealed native traces; no model, new human rules or new simulator calls."""
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import gzip,json,hashlib
HOME=Path(__file__).resolve().parent
ED=((0,1),(2,3),(0,2),(1,3))
def b(x):return json.dumps(x,ensure_ascii=True,separators=(',',':')).encode()
def worker(i):
 f=HOME/'field'; path=f/f'run_{i}.jsonl.gz';cts=Counter();examples={}
 def summarize(B):
  mix={k:v for k,v in B.items() if min(x[0] for x in v)<0<max(x[0] for x in v)}
  return mix,sum(min(sum(x[0]>0 for x in v),sum(x[0]<0 for x in v)) for v in mix.values())
 with gzip.open(f/f'verified_{i}.json.gz','rb') as h: parsed=iter(json.load(h))
 with gzip.open(path,'rb') as h:
  for line in h:
   if line.startswith(b'["scene_and_ties"'):
    r=next(parsed);d=r['d'];t,fr,to=r['rules'][d//2];lo,hi=map(str,ED[d]);waves=[defaultdict(list) for _ in range(3)];seen=set()
   elif line.startswith(b'["independent"'):
    raw,z,_=json.loads(line)[1];j=raw['t']-40;assert z[d]==r['Z'][j][d];y=z[d]//12;ef=y//3-y%3
    if not ef:continue
    left=raw['ctrl'][lo];right=raw['ctrl'][hi];assert r['HS'][j][1] and left['sub'][t]==fr and right['sub'][t]==to
    assert left['tr'][:t]==right['tr'][:t] and left['tr'][t][:2]==right['tr'][t][:2] and left['sub'][:t]==right['sub'][:t]
    seen.add(int(ef>0));cts['nonzero']+=1
    short=b(r['HS'][j]); pre=b([left['tr'][:t],left['sub'][:t],left['tr'][t][:2],left['sub'][t]])
    next_pub=right['tr'][t+1][:2] if t+1<len(right['tr']) else None
    post=b([right['tr'][t][2],next_pub])
    for g,key in zip(waves,[(short,),(short,pre),(short,pre,post)]):g[key].append((ef,raw['t'],y))
   elif line.startswith(b'["end"'):
    cts['n']+=1;cts['chosen_both']+=int(len(seen)==2)
    for nm,table in zip(('short','full_public_prefix','plus_next_public'),waves):
     mix,lb=summarize(table);cts[nm+'_cases']+=bool(mix);cts[nm+'_groups']+=len(mix);cts[nm+'_minority']+=lb
     for key,vs in mix.items():
      root=r['root']; k=nm
      if k not in examples or root<examples[k]['root']:
       p=next(v for v in vs if v[0]>0);q=next(v for v in vs if v[0]<0);examples[k]=dict(root=root,source=r['source'],t=t,rule=[t,fr,to],edge=d,tapes=[p[1],q[1]],delta=[[v[2]//3-1,v[2]%3-1] for v in (p,q)],hashes=[hashlib.sha256(s).hexdigest() for s in key])
 assert next(parsed,None) is None
 return cts,examples
def main():
 with ProcessPoolExecutor(8) as p:rr=list(p.map(worker,range(8)))
 c=Counter();es={}
 for z,examples in rr:
  c.update(z)
  for k,ex in examples.items():
   if k not in es or ex['root']<es[k]['root']:es[k]=ex
 a=json.loads((HOME/'opportunity.json').read_bytes())['field'];assert [c[k] for k in ('n','chosen_both','short_cases','short_minority')]==[a[k] for k in ('cases','chosen_both','chosen_both_with_exact_state_conflict','minimum_observed_sign_errors_for_exact_deterministic_local_rule')]
 assert c['plus_next_public_cases']<=c['full_public_prefix_cases']<=c['short_cases']
 out=dict(counts=dict(c),examples=es,description='Post-hoc opportunity diagnostic on the previously audited 48 native traces per case; not model performance. Full prefix refines the 27-feature input with all lower-side public observations, baseline and issued/executed actions up to the proposed edit, excluding the executed action at that edit. Final refinement adds only the edited controller execution for that step and its first subsequent public observation (or no next observation); no return or reference is exposed. Counts include exact same-case conflicts among nonzero outcomes; absence of identical histories after refinement does not show generalization or prove determinism.')
 with (HOME/'prefix_opportunity.json').open('x',encoding='utf8') as h:json.dump(out,h,ensure_ascii=False,indent=2)
 print(dict(c))
if __name__=='__main__':main()

