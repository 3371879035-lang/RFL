"""One purchased root counted once even if two candidate explanations nominate the same action."""
import gzip,json
from pathlib import Path
from collections import Counter
E=Path(__file__).resolve().parent;cfg=json.loads((E/'contract.json').read_bytes())
def order(a,b):return int(a!=b and a&b==b)-int(a!=b and a&b==a)
out={m:Counter() for m in ('uniform','directed')}
for i in cfg['sources']:
    with gzip.open(E/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            e=json.loads(line)
            if e['event']=='request':request=e
            if e['event']=='observation':
                for m in e['buyers']:
                    picks=request['predictions'][m][str(e['root'])];z=e['ys'];labels=[z[a] for a in picks];d=[order(a,labels[0]) for a in labels[1:]]
                    c=out[m];c['bought']+=1
                    if len(set(picks))<=1:continue
                    c.update(different_forecast_actions=1,different_final_goal_masks=int(len(set(labels))>1),strict_vs_current=int(any(d)),positive_vs_current=int(1 in d),negative_vs_current=int(-1 in d),no_change_in_goal_masks=int(len(set(labels))==1))
            if e['event']=='checkpoint' and e['cycle']==6:break
with (E/'practice_yield.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2);f.write('\n')
print(out)
