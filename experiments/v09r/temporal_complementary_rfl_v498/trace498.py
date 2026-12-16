"""Post-stop attribution on sealed arrays. No new choices or score calls."""
from audit498 import read,raw,save
import numpy as np
from collections import Counter
cases=raw('T.cover');proofs=raw('T.cgrade')
by=Counter();winners=Counter();ranks=Counter();events=Counter()
for h,proof in zip(cases,proofs,strict=True):
 if not proof:continue
 pool,scores=h['second'];idx=h['coverage'];old=set(np.argsort(-scores)[:7])
 term=h['terminal'];menu=term['menu'];rawv=term['raw'];final=term['pick']
 events['terminal_'+('A' if not final else 'O' if final==1 else 'AB' if len(menu[final])==2 else 'B')]+=1
 I=[menu.index(pool[j]) for j in idx]
 p=1/(1+np.exp(-np.clip(rawv[:,2],-30,30)))
 W=set().union(*(set(f['wins'].get(0,[])) for f in proof))
 events['top7_'+str(int(bool(W&old)))+'_cover_'+str(int(bool(W&set(idx))))]+=1
 if not W&set(idx):continue
 J=[menu.index(pool[j]) for j in idx if j in W]
 by['n']+=1
 by['chosen_'+('A' if not final else 'O' if final==1 else 'AB' if len(menu[final])==2 else 'B')]+=1
 by['strict_AB_p_gt_A']+=int(max(p[J])>p[0])
 by['any_AB_p_gt_A']+=int(max(p[I])>p[0])
 by['strict_AB_p_gt_best_single']+=int(max(p[J])>max(p[k] for k,q in enumerate(menu) if len(q)<2))
 by['raw_dual_top_strict']+=int(int(p.argmax()) in J)
 by['AB_strict_support_top']+=int(I[int(rawv[I,11].argmax())] in J)
 by['retrieval_top_strict']+=int(idx[0] in W)
 by['select_same_as_ref']+=int(term['ref']==final)
 for f in proof:
  win=set(f['wins'].get(0,[])) & set(idx)
  if not win:continue
  ranks[min(idx.index(i)+1 for i in win)]+=1
  winners[tuple(v['bit'] for v in f['decisions']['pick'])[-1]]+=1
results=read('gateT.json')['report'];details=results['bills']['r']['details']
def ledger(rows):
 u=np.array([r['actual'] for r in rows]);v=np.array([r['quoted'] for r in rows])
 ab=lambda x:[float(x[:,0].sum()-x[:,1].sum()),float(x[:,0].sum())]
 return dict(n=len(rows),price=ab(v),observed=ab(u))
ordered=sorted(details,key=lambda r:r['quoted'][0]-max(0,r['quoted'][1]))
save('attribution.json',dict(chosen=dict(events),retained=dict(by),first_strict_slot=dict(ranks),chosen_on_strict_tapes=dict(winners),purchase_tertiles=[ledger([ordered[i] for i in ix]) for ix in np.array_split(np.arange(len(ordered)),3)]))
