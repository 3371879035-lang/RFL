"""NumPy only: a new question must be chosen before its genuine observation is opened."""
from pathlib import Path
import json
import numpy as np
from adapter417 import make_public
from actor418 import Model,sym
from pair419 import Chooser,context,describe,side
def run():
 d=Path(__file__).resolve().parent;A=Model(d/'embed.npz',[d/'fold0.npz',d/'fold1.npz'],d/'critic.npz');C=Chooser([d/'chooser0.npz',d/'chooser1.npz'],d/'ridge.npz');cases=json.loads((d/'cases.json').read_text(encoding='utf8'));out=[]
 for v in cases:
  c=make_public(v['trace'],v['public_root']);r=c['root'];x=c['px'];st=c['stats'];inc=c['inc'];b=A.prepare(r,x,st,inc);s=int(A.view(b,inc,[])['bid'][0].argmax());ex=v['observed'];assert ex[0]['side']==s;ctx=context(A,r,x,st,inc);reserved,prior,_=C.book(A,ctx,inc,s);o=int(sym(np.array(ex[0]['receipt'])));D=describe(A,*ctx,inc,s,o);pred,rd,J,_=C.predict(D);q=int(side(pred[0],D['oldgap'][0],s));side2=s if not q else 1-s;assert ex[1]['side']==side2;receipt=int(sym(np.asarray(ex[1]['receipt'])));finish=int(D['route'][0,q,receipt]);masked=int(D['pre'][0,q]);native=-1 if not finish else int(s if finish==1 else 1-s);h=[(s,o),(side2,receipt)];assert native==int(A.view(b,inc,h)['old'][0]);result=dict(id=v['id'],before_first=int(reserved),after_first=q,first_receipt=o,second_receipt=receipt,stop_after_first=int(D['stop'][0]),masked=masked,final=finish,paired_forecast=float(pred[0]),marginal_probability_of_different_final_actions=float(1-J[0,[0,4,8]].sum()),scope='one funded case; no future label, unopened branch or budget auction in the replay')
  exp=v['expected'];assert all(result[n]==val for n,val in exp.items());out.append(result)
 print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':run()

