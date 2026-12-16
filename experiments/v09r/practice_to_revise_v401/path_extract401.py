"""Materialize supervised targets only from independently experienced future continuations in PRACTICE."""
from course401 import *
import json,gzip,sys,time,concurrent.futures as cf
P=Path(__file__).resolve().parent
def extract(arg):
 d,out=arg;outs={};A={};R={}
 with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
  for s in f:
   if '"anchor"' in s[:48]:
    y=json.loads(s);A[y[0],y[3]]=y
   elif '"end"' in s[:54] and (('"first_experiment"' in s[:34]) or ('"independent_confirmation"' in s[:39]) or ('"later_outcomes"' in s[:29])):
    y=json.loads(s);R[y[0],y[3]]=(y[12],y[13])
 for k in 'UT':
  F=json.loads((d/(k+'_evidence.json')).read_bytes())
  for c in F['cases']:
   a=A[k,c['anchor']];cut=c['cut'];g=a[7];n=c['nominal'];q=c['q'];ids=[s[1] for s in c['raw_slates']];prog=[[(R[k,i]) for i in row] for row in ids];outcome=c['joint'];prior=np.asarray(c['prior'],'f');ix=lambda b,p:prog[b][p]
   xx=ctx(a[11],a[8],g,a[12][-1],a[13][-1],prior,c['raw_network']);one=course(ix(0,q),ix(0,5),cut);v=c['plans']['adaptive']['probe']
   two=[course(ix(1,p),ix(1,4),cut) for p in range(6)];obs=[measured(ix(1,p)[0],ix(1,4)[0],outcome[1][p],cut) for p in range(6)]
   y=[passive(ix(2,p)[0],ix(2,4)[0],c['future'][0][p],cut) for p in range(6)]
   for name,val in dict(x=xx,prior=prior,one=one,second=np.stack(two),q=q,n=n,goal=g,root=c['root'],meta0=v,meta1=obs,y=y,track=int(k=='T')).items():outs.setdefault(name,[]).append(val)
 with out.open('xb') as f:np.savez_compressed(f,**{k:np.asarray(v) for k,v in outs.items()})
 return len(outs['root'])
def main():
 r=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();seen=set();last=0
 with cf.ProcessPoolExecutor(max_workers=2) as pool:
  while True:
   tasks=[]
   for p in r.glob('[0-7]/*_practice/cost.json'):
    d=p.parent;key=(int(d.parent.name),int(d.name[:3]))
    if key not in seen:seen.add(key);tasks.append((d,out/f'{key[0]}_{key[1]:03}.npz'))
   if tasks:last+=sum(pool.map(extract,tasks));print(len(seen),last,flush=True)
   if (r/'practice_end.json').is_file():
    goal=json.loads((r/'practice_end.json').read_bytes())['waves']*len(json.loads((r/'start.json').read_bytes())['cfg']['sources'])
    if len(seen)==goal:break
   if (r/'exit.json').exists() and not json.loads((r/'exit.json').read_bytes())['complete']:raise RuntimeError('source incomplete')
   time.sleep(4)
 (out/'coverage.json').write_text(json.dumps(dict(panels=len(seen),cases=last)),encoding='utf8')
if __name__=='__main__':main()
