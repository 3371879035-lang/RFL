from pathlib import Path
from collections import Counter
import json
D=Path(__file__).resolve().parent.parent
def read(k):return json.loads((D/(k+'.json')).read_bytes())
a=Counter()
for x in read('streams'):
 for block in x['arms'][0]:
  log=block['log']
  for ix,l in enumerate(log):
   ev=l.get('diagnostic') or {}
   if ev.get('post_code')!=2:continue
   a['delay']+=1;a['escaped']+=int(l['y'][2])
   if not ev['back']: continue
   k=ev['back'][0];a['proposals']+=1
   post=log[ix+1:]
   a['next']+=int(bool(post and post[0]['i']==k))
   a['later']+=int(any(m['i']==k for m in post))
   a['checkpoint']+=block['held']==k
   if sum(m['n'] for m in post)<256:a['short']+=1
   elif any(m['k']=='probe' for m in log[:ix+1]):a['slot_spent']+=1
   else:
    a['slot_open']+=1
    a['priced']+=int(any((m.get('decision') or {}).get('candidate')==k for m in post))
    a['later_wins']+=int(any(m['k']=='probe' and m['i']==k and m['y'] and m['y'][2] for m in post))
    a['bought']+=int(any(m['k']=='probe' and m['i']==k for m in post))
b=Counter();grades=read('cg')
for z in read('challenge'):
 d=z['check'];e=d.get('diagnostic') or {}
 if e.get('back'):
  k=e['back'][0];b['proposed']+=1;b['submitted']+=d['after']['i']==k
  ix=z['kept'][k-(len(z['menu'])-len(z['kept']))]
  assert z['all'][ix]==z['menu'][k]
  g=next(a for a in grades if a['r']==z['r'])
  for row in g['rows']:
   if not row['fix']:continue
   b['replicated_rows']+=1; b['feasible']+=bool(row['wins'])
   for j,bo,xx,y,u,*_ in row['wins']:
    if j==ix:
     b['would_escape']+=1;b['would_strict']+=int(not bo and min(xx,y,u)>=0)
print(json.dumps(dict(online=a,challenge=b)))