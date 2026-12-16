"""Extract feedback424.zip and run python -B replay424.py. Only the selected edit's three public receipts are included."""
from pathlib import Path
import json,numpy as np
from adapter417 import make_public
from actor418 import Model,sym
from pair419 import Chooser
from actor420 import Reader
from actor422 import Bank,features,apply,format_rule
from parent422 import parents
from inference424 import card,read_receipt
def main():
 d=Path(__file__).resolve().parent;cfg=json.loads((d/'cases.json').read_text(encoding='utf8'))
 M=Model(d/'embed.npz',[d/'fold0.npz',d/'fold1.npz'],d/'critic.npz');C=Chooser([d/f'chooser{i}.npz' for i in range(2)],d/'ridge.npz');R=Reader([d/f'read{i}.npz' for i in range(2)],cfg['kappa']);w421=[dict(np.load(d/f'gate{i}.npz')) for i in range(2)];B=Bank(d/'memory.npz');wk=lambda f:dict(np.load(d/f));w={k:wk('424_'+k+'.npz') for k in ('full','typed','sign')};w['p']=[wk(f'424_p{i}.npz') for i in range(2)];eq=B,np.load(d/'halves.npz')['Y'],w,wk('matched.npz'),wk('mine.npz'),wk('m423_rank.npz');out=[]
 for raw in cfg['cases']:
  z=make_public(raw['trace'],raw['root']);rt,px,st,inc=[z[n] for n in ('root','px','stats','inc')];s=int(M.view(M.prepare(rt,px,st,inc),inc,[])['bid'][0].argmax());a,t4,t5=raw['visible'];assert a['side']==s;tok=int(sym(np.asarray(a['receipt'])));p=parents(M,C,R,w421,B,rt[None],px[None,:2],st[None],np.array([inc]),np.array([s]),np.array([tok]))[0];assert p['J']==t4['side'];tok4=int(sym(np.asarray(t4['receipt'])));c=card(eq,p,tok4,np.asarray(t4['x'],np.float32),inc);assert c['q']==t5['relative'];ft=features(t5['x'],B.features,B.cuts);k=int(sym(np.asarray(t5['receipt'])));obs=[k,int(apply(ft,c['cond'])),int(apply(ft,c['oldcond']))];acts=read_receipt(c,obs);ref=raw['expect'];assert acts==ref['acts'] and c['cond']==ref['rule'] and obs==ref['obs'];v=c['V']['full'][obs[1]][k];np.testing.assert_allclose(v,ref['value'],atol=1e-6,rtol=4e-5);out.append(dict(case=raw['name'],question=c['q'],condition=format_rule(c['cond'],B.features,B.cuts),seen=obs,prior=c['m'],after=v,unread=acts['unread'],retained=acts['full']))
 print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
