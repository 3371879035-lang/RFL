"""Post-audit descriptive splits. Never supplies a training or primary metric."""
from pathlib import Path
import json
import numpy as np
from collections import Counter,defaultdict
def load(s):return json.loads((Path(__file__).resolve().parent.parent/(s+'.json')).read_bytes())
def classify(x):
 h=np.array(x[-19:-11]).reshape(2,4)[:,:3].max(0)
 return ('align','conflict','drift')[h.argmax()] if h.max()>0 else 'unknown'
def fail(b):return sum(int(l['y']!=None and l['y'][2]==0) for l in b['log'])
def prob(b):return [l for l in b['log'] if l['k']=='probe']
out={};F=Counter();table=defaultdict(Counter);ex=Counter()
for d in load("memory"):
 for j,b in enumerate(d["soft"][:5]):
  u=d['br'][2+j][1]
  group=str((len(prob(u)),len(prob(b))))
  F[group]+=fail(b)-fail(u)
  for l in b['log']:
   if not l.get('decision'):continue
   x=l['decision']['x'];v=l['decision']['value'];k=classify(x)
   s=table[k];s['decisions']+=1
   if l['k']!='probe':continue
   s['paid']+=1;s['steps']+=l['n'];s['paid_fail']+=int(l['y'][2]==0)
   s['pred_practice']+=v[-3];s['pred_reach']+=v[-2];s['pred_interpret']+=v[-1]
   s['net']+=v[2]
   ex['cert_probe']+=int(x[55]!=0)
out.update(extra_fail=F,signal=table)
out['reopens']=[]
for z in load('challenge'):
 for l in z['recovery']:
  if l['e'][-1]:out['reopens'].append([z['r'],l['e'][1],l['e'][5],l['pick']==l['e'][0],l['diag']['first'] if l['diag'] else None,l['escape']])
print(json.dumps(out,indent=1))