"""Export non-pickle weights then reproduce all learned held decisions without calling the environment."""
from pathlib import Path
import sys,os
for a in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[a]='1'
import json,pickle,zipfile,gzip,hashlib,numpy as np
from collections import Counter
from portable407 import Model
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def ck(a,b):assert np.allclose(a,b,rtol=2e-11,atol=2e-12)
def main():
 run=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();sources=j(run/'start.json')['sources'];n=0;waves=0;abl=Counter()
 for i in sources:
  md=run/'models'/str(i)
  with (md/'students_and_bank.pkl').open('rb') as f:cards=pickle.load(f)
  with (md/'final.pkl').open('rb') as f:teachers=pickle.load(f)
  m={}
  for k in 'UT':
   w,roots,x,y=cards[k]
   with (out/f'{i}_{k}.npz').open('xb') as f:np.savez_compressed(f,warm=w,history=roots,X=x,Y=y,teacher=teachers[k].w,assignments=teachers[k].n)
   m[k]=Model(out,i,k)
  for d in sorted((run/'capture'/str(i)).glob('*_blind')):
   lock=j(d/'issued_courses.json');needed={};data={}
   for k in 'UT':
    data[k]=j(d/(k+'_cases.json'));needed[k]={r['first'][0] for r in data[k] if 'students' in r}
   paths={}
   with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
    for row in f:
     a=json.loads(row)
     if a[2]=='episode' and a[3] in needed[a[0]]:paths[a[0],a[3]]=a[9]
   for k in 'UT':
    plan=lock[k];W,chosen,scores=m[k].issue_lesson(plan['roots'],plan['permutations']);ck(scores,plan['forecast']);waves+=1
    for r in data[k]:
     if 'students' not in r:continue
     idx=r['arms']['learned'];assert chosen+2==idx;s=r['students'][str(idx)]
     q,pending=m[k].choose_trial(W,paths[k,r['first'][0]],r['g'],r['opts']);assert q==s['q'];ck(pending[0][-1].mean(0),s['pre'])
     trust,pred,nom,unch=m[k].after_trial(pending,r['observed'][str(q)]);ck(trust,s['w']);ck(pred,s['post']);assert nom==s['nom'] and unch==s['without']
     assert m[k].after_confirmation(r['confirmed'][str(nom)][1])==s['keep'];n+=1
     # Same true probe, full untouched menu on later tapes. These are nomination effects, not adoption tests.
     pay=pending[1][:-1];obs=r['observed'][str(q)][1];prior=pay.mean(1);only_local=prior.copy();only_local[q]=.5*(prior[q]+obs)
     only_trust=pay@np.array([trust,1-trust]);both=only_trust.copy();both[q]=.5*(both[q]+obs)
     choices=dict(neither=int(np.argmax(prior)),local=int(np.argmax(only_local)),trust=int(np.argmax(only_trust)),full=int(np.argmax(both)))
     assert choices['neither']==unch and choices['full']==nom
     future=r['future'];result={j:sum(t['y'][str(v)][1] for t in future)/len(future) for j,v in choices.items()};abl['roots']+=1
     for label,v in result.items():abl['nominal_utility_sum_'+label]+=v
     for lhs,rhs in [('trust','neither'),('local','neither'),('full','neither'),('full','local'),('full','trust')]:
      key=lhs+'_vs_'+rhs;abl[key+'_different']+=choices[lhs]!=choices[rhs];dv=result[lhs]-result[rhs];abl[key+'_win']+=dv>0;abl[key+'_loss']+=dv<0;abl[key+'_tie']+=dv==0
 with (out/'nomination_ablation.json').open('x',encoding='utf8') as f:json.dump(dict(abl),f)
 with (out/'verified.json').open('x',encoding='utf8') as f:json.dump(dict(held_failed_tasks=n,locked_courses=waves,sources=sources,environment_calls=0),f)
 z=P/(out.name+'.zip')
 with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as f:
  for p in sorted(out.iterdir()):f.write(p,p.name)
  for nom in ('portable407.py','learner407.py','PROTOCOL.md','USAGE.md'):f.write(P/nom,nom)
 print(json.dumps(dict(file=z.name,bytes=z.stat().st_size,sha256=hashlib.sha256(z.read_bytes()).hexdigest(),tasks=n,windows=waves)))
if __name__=='__main__':main()

