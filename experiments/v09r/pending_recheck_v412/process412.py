"""Was 'zero' caused by a no-trigger trial, or did locally different trajectories still end at the same utility?"""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys
P=Path(__file__).resolve().parent
def rd(f):return json.loads(f.read_bytes())
def main():
 o=P/sys.argv[1];base=rd(o/'summary.json');c=defaultdict(Counter);cross=defaultdict(Counter)
 for d in sorted((o/'capture').glob('*/*_blind')):
  for k in 'UT':
   rows=rd(d/(k+'_cases.json'));roots={r['rt']:r for r in rows}
   for payer in rows:
    if payer.get('kind')!='payer':continue
    receiver=roots[payer['plan']['recipient']]
    for n in ('full','random','pre','unlinked','similar'):
     addr=payer['plan']['return_to'][n]
     if addr is None:continue
     rt,j=addr;old=roots[rt];a=receiver['last'][n];new=receiver['third']['y'][str(a)];re=payer['returns'][str(rt)]['y'][str(j)];original=[d0['y'][str(j)] for candidate,d0 in ((old['q'],old['first_test']),(old['s'],old['second_test']),(old['b0'],old['third'])) if candidate==j]
     Y=sum(t['y'][str(j)][1] for t in old['future'])/8;v=Y if re[1]>0 else 0;assert all(z[1]==0 for z in original)
     tag='exact' if receiver['opts'][a]==old['opts'][j] else 'aligned'
     for label in ('all',tag,'receiver_cat_'+str(new[0]),'old_initial_max_cat_'+str(max(z[0] for z in original)),'retry_cat_'+str(re[0])):
      s=c[n+'_'+label];s.update(n=1,triggered=int(re[0]>0),local_state_changed=int(re[0]==3),zero_final=int(re[1]==0),local_change_zero_final=int(re[0]==3 and re[1]==0),pos=int(re[1]>0),neg=int(re[1]<0),rescued=int(v>0),harmed=int(v<0),amount=v)
     cross[n][f'{new[0]}:{new[1]} -> {re[0]}:{re[1]}']+=1
 assert c['full_all']['n']==base['arms']['full'].get('returned',0)
 with (o/'process_signals.json').open('x',encoding='utf8') as f:json.dump(dict(groups=c,cross=cross,definitions='cat0 no conditional request match; 1 matched but no measured local difference; 2 changed delivered actions; 3 changed public state within three following steps. Only paid and measured cases.'),f,ensure_ascii=False,indent=2)
 print(c['full_all'])
if __name__=='__main__':main()
