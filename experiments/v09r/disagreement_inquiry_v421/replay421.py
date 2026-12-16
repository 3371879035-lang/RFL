"""Offline NumPy model: the actor only receives its own two real receipts, not the other paid arm."""
from pathlib import Path
import json,numpy as np
from adapter417 import make_public
from actor418 import Model,sym
from pair419 import context,describe,side,Chooser
from actor420 import Reader
from actor421 import prep,decide,D,DU
def run():
 d=Path(__file__).resolve().parent;cfg=json.loads((d/'cases.json').read_text(encoding='utf8'))
 M=Model(d/'embed.npz',[d/'fold0.npz',d/'fold1.npz'],d/'critic.npz');C=Chooser([d/'chooser0.npz',d/'chooser1.npz'],d/'ridge.npz');R=Reader([d/'read0.npz',d/'read1.npz'],cfg['kappa']);ww=[dict(np.load(d/f'gate{i}.npz')) for i in range(2)];out=[]
 for case in cfg['cases']:
  z=make_public(case['trace'],case['root']);rt=z['root'][None];px=z['px'][:2][None];st=z['stats'][None];inc=np.array([z['inc']]);bu=M.prepare(rt[0],px[0],st[0],int(inc[0]));s=np.argmax(M.view(bu,int(inc[0]),[])['bid'],axis=1);one,two=case['visible'];assert int(s[0])==one['side'];o=np.atleast_1d(sym(np.array(one['receipt'])));ctx=context(M,rt,px,st,inc);ds=describe(M,*ctx,inc,s,o);rel=side(C.predict(ds)[0],ds['oldgap'],s);oldq=np.where(rel,1-s,s);a=decide(prep(ctx,rt,px,st,inc,s,o,R),ww,oldq,np.zeros(1,int))
  q=int(a['q'][0]);assert q==two['side'];obs=int(sym(np.array(two['receipt'])));action=int(a['arms']['new'][1][0,obs]);exp=case['expected'];assert action==exp['action'];l=dict(id=case['id'],first=int(s[0]),question=q,actual_signed=int(DU[obs]),local_before=float(a['g'][0]),local_after=float(a['gpost'][0,q,obs]),predicted_after=a['post'][0,q,obs].tolist(),action=action);np.testing.assert_allclose([l['local_before'],l['local_after'],*l['predicted_after']],[exp['w'],exp['wpost'],*exp['predicted']],rtol=3e-6,atol=3e-8);out.append(l)
 print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':run()
