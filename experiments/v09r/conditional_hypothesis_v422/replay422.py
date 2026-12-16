from pathlib import Path
import numpy as np,json
from adapter417 import make_public
from actor418 import Model,sym
from pair419 import Chooser
from actor420 import Reader
from actor422 import Bank,features,apply,format_rule
from parent422 import parents,issue,receive_one,D
def main():
 d=Path(__file__).resolve().parent;cfg=json.loads((d/'cases.json').read_text(encoding='utf8'));M=Model(d/'embed.npz',[d/'fold0.npz',d/'fold1.npz'],d/'critic.npz');C=Chooser([d/'chooser0.npz',d/'chooser1.npz'],d/'ridge.npz');R=Reader([d/'read0.npz',d/'read1.npz'],cfg['kappa']);ws=[dict(np.load(d/f'gate{i}.npz')) for i in range(2)];B=Bank(d/'memory.npz');models={m:dict(np.load(d/(m+'.npz'))) for m in ('mine','null','placebo')};out=[]
 for raw in cfg['cases']:
  z=make_public(raw['trace'],raw['root']);rt,px,st,inc=[z[n] for n in ('root','px','stats','inc')];s=int(M.view(M.prepare(rt,px,st,inc),inc,[])['bid'][0].argmax());first,a,v=raw['visible'];assert first['side']==s;tok=int(sym(np.asarray(first['receipt'])));p=parents(M,C,R,ws,B,rt[None],px[None,:2],st[None],np.array([inc]),np.array([s]),np.array([tok]))[0];assert p['J']==a['side'];o=int(sym(np.asarray(a['receipt'])));card=issue(B,p,o,np.asarray(a['x'],np.float32),models,0);q=card['q'];assert q==v['relative'];x=np.asarray(v['x'],np.float32);sign=int(v['signed'])+2;bit=int(apply(features(x,B.features,B.cuts),card['mine']));action=receive_one(card['arms']['new'],sign,x,card,B);g=card['gp'][q][bit][sign];e=raw['expected'];assert action==e['action'] and bit==e['bit'] and card['mine']==e['rule'];np.testing.assert_allclose([card['g'],g],[e['g'],e['post']],rtol=3e-5,atol=8e-7);out.append(dict(id=raw['id'],condition=format_rule(card['mine'],B.features,B.cuts),asked=q,observed_condition=bit,verified_sign=sign-2,trust_before=card['g'],trust_after=g,kept=action))
 print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
