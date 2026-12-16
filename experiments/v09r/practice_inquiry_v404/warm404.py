"""Start with old actual practice only. Initial readers/values for each source exclude that entire source."""
from pathlib import Path
import pickle,json,sys,os,hashlib,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from adaptive404 import Learn,receipt,target_future
P=Path(__file__).resolve().parent;A=P.parent/'testable_process_v403'
def load(p):return json.loads(p.read_bytes())
def dump(p,x):
 with p.open('xb') as f:pickle.dump(x,f,protocol=5)
def un(p):
 with p.open('rb') as f:return pickle.load(f)
def records(i):
 ans=[]
 for folder in sorted((A/'comp_train'/str(i)).glob('*_practice')):
  for k in 'UT':
   for z in load(folder/(k+'_records.json')):
    if 'alts' not in z:continue
    a=z['alts'];X=np.array([v['xf'] for v in a]);rr=np.array([[receipt(q,z['sg']) for q in v['tests']] for v in a]);ans.append((i,k,z['rt'],X,rr[:,0],rr[:,1],target_future(rr[:,2:])))
 return ans
def combine(acc,stats,ids):
 for a in ids:
  for t,v in zip(acc,stats[a]):
   t.A+=v.A-4*np.eye(len(v.A));t.b+=v.b;t.rows+=v.rows;t.mass+=v.mass;t.roots+=v.roots
def worker(arg):
 i,output=arg;output=Path(output);data,st=un(output/'tuition.pkl');others=[j for j in data if j!=i];al=load(A/'comp_fit/fit.json')[str(i)]['alpha'];model=Learn(404100+i,[al['scalar'],al['rich']]);combine(model.ra,st,others)
 for v in others:
  ind=[q for q in others if q!=v];aux=Learn(0,[0,0]);combine(aux.ra,st,ind);RR=[t.fit() for t in aux.ra]
  for _,k,rt,X,r,s,y in data[v]:model.add_value(X,r,s,y,RR)
 policy=model.fit('warm_source_omitted',70);dump(output/f'{i}.pkl',(model,policy));return dict(source=i,suppliers=others,roots=model.ra[1].roots,question_roots=model.qroot,network_steps=model.grad)
def main():
 out=P/sys.argv[1];out.mkdir();cfg=load(P/'contract.json');a=load(A/'comp_taudit/evidence.json');assert load(A/'comp_train/exit.json')['complete'];S=list(range(8));data={i:records(i) for i in S};sts={};assert sum(map(len,data.values()))==a['n']['eligible']
 for i,rr in data.items():
  ac=Learn(0,[0,0])
  for _,k,rt,X,r,s,y in rr:ac.add_reader(X,r,s,y)
  sts[i]=ac.ra
 dump(out/'tuition.pkl',(data,sts));st=time.monotonic()
 with ProcessPoolExecutor(4) as ex:results=list(ex.map(worker,[(i,str(out)) for i in S]))
 (out/'result.json').write_text(json.dumps(dict(results=results,seconds=time.monotonic()-st,receipt_source='V403 comp_train only',code_hash={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('contract.json','adaptive404.py','warm404.py')})),encoding='utf8');print(results)
if __name__=='__main__':main()
