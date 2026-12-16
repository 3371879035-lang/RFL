from pathlib import Path
import numpy as np,json
from adapter417 import make_public
from actor418 import Model,sym
from pair419 import Chooser
from actor420 import Reader
from actor422 import Bank,features,apply,format_rule
from parent422 import parents
from policy423 import card,reply
def main():
 d=Path(__file__).resolve().parent;cfg=json.loads((d/'cases.json').read_text(encoding='utf8'));M=Model(d/'embed.npz',[d/'fold0.npz',d/'fold1.npz'],d/'critic.npz');C=Chooser([d/'chooser0.npz',d/'chooser1.npz'],d/'ridge.npz');R=Reader([d/'read0.npz',d/'read1.npz'],cfg['kappa']);ws=[dict(np.load(d/f'gate{i}.npz')) for i in range(2)];B=Bank(d/'memory.npz');yh=np.load(d/'halves.npz')['Y'];old={k:dict(np.load(d/(k+'.npz'))) for k in ('mine','null','placebo')};new={k:dict(np.load(d/('m423_'+k+'.npz'))) for k in ('rank','incident','sign')};out=[]
 for raw in cfg['cases']:
  z=make_public(raw['trace'],raw['root']);rt,px,st,inc=[z[n] for n in ('root','px','stats','inc')];s=int(M.view(M.prepare(rt,px,st,inc),inc,[])['bid'][0].argmax());first,a,v=raw['visible'];assert first['side']==s;tok=int(sym(np.asarray(first['receipt'])));p=parents(M,C,R,ws,B,rt[None],px[None,:2],st[None],np.array([inc]),np.array([s]),np.array([tok]))[0];assert p['J']==a['side'];o=int(sym(np.asarray(a['receipt'])));c=card(B,yh,p,o,np.asarray(a['x'],np.float32),inc,new,old,0);q=c['q'];assert q==v['relative'];x=np.asarray(v['x'],np.float32);sv=int(v['signed'])+2;b=int(apply(features(x,B.features,B.cuts),c['rule'][q]));act=reply(B,c,c['arms']['new'],sv,x);e=raw['expect'];assert c['rule']==e['rules'] and act==e['action'] and b==e['bit'];ph=c['posterior'][q][b][sv];np.testing.assert_allclose(ph,e['ph'],rtol=4e-5,atol=9e-7);out.append(dict(case=raw['name'],question=q,rule=format_rule(c['rule'][q],B.features,B.cuts),matched=b,signed=sv-2,rank_before=c['pi'],rank_after=ph,retained=act))
 print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
