"""The deployed value head takes public context and its own past receipts, not study/source identifiers."""
from pathlib import Path
import numpy as np
from reuse404 import Transfer,Head,design
class PublicTransfer(Transfer):
 def public_choose(self,x,g,menu,edits,draw):return super().choose(x,g,0,'U',menu,edits,draw)
def train(practice,trial,out):
 from fit_reuse404 import rec
 import json,pickle
 BP=[];SS=[];RR=[];n=0
 for i,k,x,r in rec(practice,'practice'):
  es=[dict(z,e=np.asarray(z['e'])) for z in r['edits']];idx,B,S,R=design(x,r['g'],0,'U',r['menu'],es);y=np.mean([v['Y'] for v in r['outcomes']],0);BP.append((B[idx],y[idx]));n+=1
  if es:
   target=y[7:]-y[[z['p'] for z in es]];SS.append((S,target));RR.append((R,target))
 model=PublicTransfer(Head(BP,404042),Head(SS,404043),Head(RR,404044))
 with (out/'model.pkl').open('xb') as f:pickle.dump(model,f,protocol=5)
 decisions={}
 for i,k,x,r in rec(trial,'trial'):
  es=[dict(z,e=np.asarray(z['e'])) for z in r['edits']];p=model.public_choose(x,r['g'],r['menu'],es,r['draw']);key=f'{i}:{k}';ds=decisions.setdefault(key,{n:dict(n=0,sum=0,wins=0,losses=0) for n in ('rich','struct')})
  y=r['outcomes'][0]['Y']
  for name,o in ds.items():
   v=y[p[name]]-y[p['base']];o['n']+=1;o['sum']+=v;o['wins']+=int(v>0);o['losses']+=int(v<0)
 for d in decisions.values():
  for o in d.values():o['admit']=o['sum']>0
 (out/'admission.json').write_text(json.dumps(decisions),encoding='utf8');(out/'fit.json').write_text(json.dumps(dict(roots=n,recipients_with_edit=len(SS),admitted={n:sum(v[n]['admit'] for v in decisions.values()) for n in ('rich','struct')})),encoding='utf8')
if __name__=='__main__':
 import sys
 # pickle under stable import name rather than __main__.
 from public404 import train
 P=Path(__file__).resolve().parent;o=P/sys.argv[3];o.mkdir();train(P/sys.argv[1],P/sys.argv[2],o)
