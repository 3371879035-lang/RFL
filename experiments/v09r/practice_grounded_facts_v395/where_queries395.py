"""Diagnose already committed A inquiries; no scoring of unseen unexecuted alternatives. Catalogue only predecision counterfactual predictions for the whole eligible question set at each bought real failure."""
from pathlib import Path as P
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json,numpy as np
D=P(__file__).resolve().parent
def js(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False)
def one(arg):
 r,i=arg;d0=r/str(i);o=defaultdict(Counter);examples={}
 for d in sorted(d0.glob('*_practice')):
  tx=d/'test_committed_before_intervention.json'
  if not tx.is_file():continue
  s=js(d/'submitted_before_service.json')['history'];tk=js(tx);rr=js(d/'personal_evidence.json')
  for k in ('U','T'):
   with np.load(d/(k+'_forecasts_before.npz')) as f:
    ev=f['aligned_ev'];piv=(ev.min(2)<0)&(ev.max(2)>0);hview=s[k];ret=hview['choices']['aligned/ret'];inds=defaultdict(list)
    for ix,(h,a,b) in enumerate(hview['paired_index']):
     if ret[h] in (a,b):inds[h].append(ix)
    for pub,e in zip(tk[k+'/D'],rr[k+'/D']):
     if not pub['trigger']:continue
     h,j,q=pub['h'],pub['at'],pub['event_index'];assert e['h']==h and j in inds[h];f0=bool(piv[j,q]);else_q=bool(piv[j].any());else_pair=bool(piv[inds[h]].any());y=e['d'];label=('chosen_pivotal' if f0 else 'missed_question_same_pair' if else_q else 'missed_other_pair' if else_pair else 'no_pivotal_prediction_at_root')
     z=o[k+'/'+label];z.update(n=1,actual_distinguishable=int(y!=0),actual_improvement_first=int(y>0),actual_improvement_second=int(y<0),views_disagree=int(np.argmax(pub['rival'][0])!=np.argmax(pub['rival'][1])))
     if label=='missed_question_same_pair' and k not in examples:
      other=int(np.flatnonzero(piv[j])[0]);examples[k]=dict(source=i,panel=d.name,root=e['root'],chosen=pub['feature'],chosen_cond=pub['if_real'],predicted_different_question=hview['questions']['aligned'][other],alt_cond=ev[j,other].tolist(),actual_chosen_answer=e['answered'],real_delta=y)
 return dict(source=i,metrics=o,examples=examples)
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');r=D/('wire1' if ap.parse_args().wire else 'run1');cfg=js(r/'start.json')['cfg'];m=js(r/'readout/all.json')['metrics'];dest=r/'question_gap';dest.mkdir();tot=defaultdict(Counter);ex={}
 with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as pool:
  for z in pool.map(one,[(r,i) for i in cfg['sources']]):
   save(dest/(str(z['source'])+'.json'),z)
   for s,t in z['metrics'].items():tot[s].update(t)
   for s,t in z['examples'].items():ex.setdefault(s,t)
 for k in ('U','T'):assert sum(t['n'] for s,t in tot.items() if s.startswith(k+'/'))==m['paid'][k+'/D']['trigger']
 save(dest/'all.json',dict(metrics=tot,examples=ex))
if __name__=='__main__':main()
