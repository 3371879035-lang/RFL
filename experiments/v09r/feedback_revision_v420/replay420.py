"""Replay only what the deployed reader could see. NumPy only."""
from pathlib import Path
import json,numpy as np
from adapter417 import make_public
from actor418 import Model,sym
from pair419 import context,describe,side,Chooser
from actor420 import Reader,VAL
def main():
 d=Path(__file__).resolve().parent;cfg=json.loads((d/'cases.json').read_text(encoding='utf8'));M=Model(d/'embed.npz',[d/'fold0.npz',d/'fold1.npz'],d/'critic.npz');C=Chooser([d/'chooser0.npz',d/'chooser1.npz'],d/'ridge.npz');V=Reader([d/'read0.npz',d/'read1.npz'],cfg['kappa']);ans=[]
 for raw in cfg['cases']:
  z=make_public(raw['trace'],raw['root']);rt=z['root'];px=z['px'];st=z['stats'];inc=z['inc'];bu=M.prepare(rt,px,st,inc);s=int(M.view(bu,inc,[])['bid'][0].argmax());first=raw['visible'][0];assert s==first['side'];o=int(sym(np.array(first['receipt'])));ctx=context(M,rt,px,st,inc);d1=describe(M,*ctx,inc,s,o);g=C.predict(d1)[0];j=1-s if int(side(g,d1['oldgap'],s)[0]) else s;paper=V.before(ctx,inc,s,o,j,st);pre=(np.asarray(paper['new_p'])[:,None,None]*np.asarray(paper['new_c'])).sum(0)@VAL;second=raw['visible'][1];assert j==second['side'];seen=int(sym(np.array(second['receipt'])));post=np.asarray(paper['new_c'])[seen]@VAL;locks={n:a[seen] for n,a in paper['routes'].items()};assert locks==raw['expected'] and int(M.view(bu,inc,[(s,o),(j,seen)])['old'][0])==locks['old'];ans.append(dict(id=raw['id'],s=s,first_receipt=o,actual_question=j,second_receipt=seen,new_before=pre.tolist(),new_after=post.tolist(),old_kept=locks['old'],new_kept=locks['new'],new_masked=locks['new_mask'],single_count_kept=locks['conjugate']))
 print(json.dumps(ans,ensure_ascii=False))
if __name__=='__main__':main()

