"""Replay two paid whole decisions from a saved public case (no simulator required)."""
from pathlib import Path
import json,numpy as np
from actor418 import Model,sym
from adapter417 import make_public
def run():
 d=Path(__file__).resolve().parent;ex=json.loads((d/'example.json').read_text(encoding='utf8'));A=Model(d/'embed.npz',[d/'fold0.npz',d/'fold1.npz'],d/'critic.npz');ans=[]
 for r in ex:
  c=make_public(r['trace'],r['root']);b=A.prepare(c['root'],c['px'],c['stats'],c['inc']);H=[];out=[]
  for ticket in r['history']:
   s=ticket['side'];v=A.view(b,c['inc'],H);p=int(np.argmax(v['bid'][0]));assert p==s;u=int(sym(np.array(ticket['receipt'])));pending=int(v['pre'][0,s]);old=int(v['old'][0]);H+= [(s,u)];t=A.view(b,c['inc'],H);a=int(t['old'][0]);assert a==ticket['chosen'] and pending==ticket['hidden'];out.append(dict(test_side=s,estimated_extra_value=v['bid'][0].tolist(),before=old,without_receipt=pending,with_receipt=a,observed_signature=u,values_before=v['v'][0].tolist(),values_after=t['v'][0].tolist()))
  ans.append(dict(tests=out,scope='same paid case; shared multi-case budget is not replayed'))
 print(json.dumps(ans,ensure_ascii=False))
if __name__=='__main__':run()

