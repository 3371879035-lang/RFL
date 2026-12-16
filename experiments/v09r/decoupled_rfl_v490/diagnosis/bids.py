"""Post-audit decomposition. Only reads sealed ledgers. No grades fed back."""
from pathlib import Path
from collections import Counter, defaultdict
import json
base = Path(__file__).resolve().parents[1]
def load(name):
    return json.loads((base/name).read_bytes())
out = defaultdict(Counter)
for u,g in zip(load('streams.json'), load('sg.json'),strict=True):
    for block,events in zip(u['arms'][0],g['backgrade'],strict=True):
        for e in events:
            t,k=e['t'],e['k']
            l,post=block['log'][t:t+2]
            rt=post.get('routing') or {}
            bid=next((x for x in rt.get('bids',[]) if x[0]==k),None)
            if not bid: group='no bid'
            elif rt['ref']!=l['i']: group='other reference'
            elif post['i']==k and post['k']=='deploy': group='direct'
            elif bid[-1]>0: group='positive not taken'
            elif post['i']==l['i'] and post['k']=='deploy': group='nonpositive and kept'
            else: group='nonpositive and others'
            v=out[group]
            v['n']+=1
            if bid:
                v['p_rescue_sum']+=8*bid[3][0]
                v['p_harm_sum']+=8*bid[3][1]
                v['forecast']+=8*bid[-1]
            for ys,*_ in e['rows']:
                q,i=ys[-2:]
                v['rescue']+=q>i
                v['harm']+=q<i
                v['net']+=q-i
assert sum(v['n'] for v in out.values())==98
assert sum(v['net'] for v in out.values())==39
print(json.dumps(out,indent=1))
