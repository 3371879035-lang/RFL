"""Paired test of the question itself, not of accumulated performance: the yoked arm paid for the other possible witness at the same source, early option and time. No native rerun."""
from pathlib import Path
import math,json,sys,argparse
from collections import defaultdict,Counter
import numpy as np
P=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_text(encoding='utf8'))
def wrap(x):return np.r_[0,x]
def choice(x):return int(wrap(x).argmax())
def main():
 a=argparse.ArgumentParser();a.add_argument('--wire',action='store_true');w=a.parse_args().wire;r=P/('wire3' if w else 'run1');end=js(r/'exit.json');assert end['complete'];C=js(r/'start.json')['cfg'];out=r/'paired_question';out.mkdir();T=defaultdict(Counter);examples={}
 for i in C['sources']:
  loc=defaultdict(Counter)
  for j in range(end['waves']):
   d=r/str(i)/f'{j:03}_practice';d1=d/'witness_chosen_before_its_outcome.json'
   if not d1.is_file():continue
   ch=js(d1);outcomes=js(d/'witness_actual_and_update.json')['receipts'];cs=js(d/'source_actual_facts.json')
   for k in ('U','T'):
    for A,Y,actual,random,sa,sy in zip(ch[k]['inquire'],ch[k]['yoked'],outcomes[k]['inquire'],outcomes[k]['yoked'],cs[k]['inquire'],cs[k]['yoked']):
     assert A['source']==Y['source'] and A['v']==Y['v'] and A['eligible']==Y['eligible'] and sa==sy
     if A['why']!='failure':continue
     v0=A['chosen'];v1=Y['chosen'];eligible=A['eligible'];assert v1==A['random_before_receipt'] and v1==Y['random_before_receipt']
     if len(eligible)<2:continue
     src=np.array(actual['source_delta']);pred=choice(src);values=[];rs=[];changed=v0!=v1
     for h,ev in [(v0,actual),(v1,random)]:
      z=eligible.index(h);res=np.array(ev['real_delta']);pre=np.array(A['prior'][z]);post=np.array(A['updated'][z]);pr=choice(pre);ps=choice(post);utility=wrap(res)
      me=dict(falsifies=int(utility[pred]<utility.max()),naive_harm=int(utility[pred]<0),different_effect=int(not np.array_equal(src,res)),effect_spread=float(abs(src-res).mean()),new_usable=int(utility.max()>0),any_meaningful_diff=int(np.ptp(utility)>0),feedback_changes_judgment=int(pr!=ps),feedback_beats_no=float(utility[ps]-utility[pr]),mse_gain=float(np.mean((pre-res)**2)-np.mean((post-res)**2)),firm_source_fix_disproven=int(src.max()>0 and utility[pred]<=0),new_opportunity_found=int(src.max()<=0 and utility.max()>0),source_judgment_regret=float(utility.max()-utility[pred]))
      values.append(me);rs.append(dict(root=ev['actual']['root'],d=res.tolist(),pre=pre.tolist(),post=post.tolist()))
     if not changed:assert values[0]==values[1]
     for group in ('all_comparable','changed_only') if changed else ('all_comparable',):
      row=loc[k+'/'+group];row.update(n=1,changed=int(changed),only_active_falsifies=int(values[0]['falsifies']>values[1]['falsifies']),only_random_falsifies=int(values[1]['falsifies']>values[0]['falsifies']))
      for n in values[0]:
       for tag,x in zip(('active','random'),values):row[tag+'/'+n]+=x[n]
     if changed and values[0]['falsifies']!=values[1]['falsifies']:
      key=k+('/exposed' if values[0]['falsifies'] else '/missed')
      if key not in examples:examples[key]=dict(source=i,wave=j,root=sa['root'],source_effect=src.tolist(),source_choice=pred,actual=rs[0],random=rs[1],options=['keep','early','late','both'])
  (out/(str(i)+'.json')).write_text(json.dumps(loc,indent=2),encoding='utf8')
  for k,row in loc.items():T[k].update(row)
 (out/'all.json').write_text(json.dumps(dict(metrics=T,examples=examples),indent=2),encoding='utf8')
if __name__=='__main__':main()
