"""Save public-observation-only runnable states and replay blinded actions, no simulator and no training."""
import gzip,json,argparse
from pathlib import Path
from collections import Counter
import numpy as np,torch
from policy400 import NAMES,Trained
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,separators=(',',':'),ensure_ascii=False)
def save(p,m):
 data={'paired':np.asarray(m['paired'])}
 for layer,weights in m['weights'].items():
  for i,(w,b) in enumerate(weights):data.update({layer+str(i)+'w':w,layer+str(i)+'b':b})
 with p.open('xb') as f:np.savez_compressed(f,**data)
def obs(tr,i):return tr[i][0]+[tr[i][1]]
def frame(tr,sub,i):
 t=min(i,len(tr));return [obs(tr,t) if t<len(tr) else None,tr[t-1][2],tr[4][2],sub[t-1],tr[4][0]]
def work(r):
 C=j(r/'start.json')['cfg'];assert j(r/'exit.json')['complete'];out=r/'portable';out.mkdir();c=Counter()
 for i in C['sources']:
  s=r/str(i);od=out/str(i);od.mkdir();M={};sel=j(s/'selection_before_blind.json')['selected'];tags=[n for n in ['initial','minute_10','minute_20','last'] if (s/(n+'.pt')).exists()]
  sd={n:torch.load(s/(n+'.pt'),map_location='cpu',weights_only=False) for n in tags}
  for k,v in sd['last'].items():
   o=od/k;o.mkdir();save(o/'ordinary.npz',v['O']);ret,rp=v['retained'];save(o/'retained.npz',rp)
   for n in tags:save(o/(n+'.npz'),sd[n][k]['R'])
   modes={n:[n,'ordinary' if n=='ordinary' else 'last'] for n in NAMES};modes['retained']=[ret,'retained'];modes.update({n+'_shadow':['shadow',n] for n in tags});pick=sel[k];modes['selected']=modes.get(pick,[pick,'predecessor']);put(o/'modes.json',modes);M[k]={n:Trained.load(o,n) for n,(act,tag) in modes.items() if act in NAMES}
  for p in range(C['blind_panels']):
   d=s/f'{p:03}_blind';rr={};ordered={}
   with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
    for line in f:
     if not line.startswith('["finish",'):continue
     z=json.loads(line);k=z[1]
     if z[2]=='whole_programs':rr[k,z[3]]=z[9:11]
   with np.load(d/'public_before.npz') as v:
    for k,pols in M.items():
     for row in j(d/(k+'_executed_whole.json'))['actual']:
      h=row['h'];x=v[k+'_x'][h];goal=int(v[k+'_g'][h]);legal=v[k+'_legal'][h];nat,sn=rr[k,row['arms']['native']['id']]
      for nm,rule in pols.items():
       if nm not in row['arms']:continue
       act=row['arms'][nm];tr,sub=rr[k,act['id']];e=rule.begin(x,row['b'],goal,legal);assert e.first_request==act['e']==sub[4];late=None
       for t in range(5,len(tr)):
        if e.done:break
        # Each call is passed only that clock's observed frame plus already delivered actions, never a terminal bit.
        side=frame(nat,sn,t) if e.needs_reference_prefix else None;a=e.next(t,frame(tr,sub,t),side);c['timely_decisions']+=1
        if a>=0:late=[t,a];break
       assert late==act['late'],(i,k,p,h,nm,late,act);c['whole_programs']+=1;c['late_issued']+=int(late is not None);c['selected_replayed']+=int(nm=='selected')
 put(out/'execution_replay.json',dict(c));print(dict(c))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);work(P/ap.parse_args().run)

