"""Descriptive paired subsets only; no simulator calls and no refitting."""
from pathlib import Path
from collections import Counter,defaultdict
import json
D=Path(__file__).resolve().parent.parent
read=lambda s:json.loads((D/(s+'.json')).read_bytes())
def stat(x):
 return (sum(l['k']=='probe' for l in x['log']),sum(l['y']!=None and l['y'][2]==0 for l in x['log']))
out=defaultdict(Counter)
for x,g in zip(read('memory'),read('tg')):
 for j,s in enumerate(x['soft'][:5],2):
  b=x['br'][j][1]
  a,f=stat(b);u,v=stat(s)
  row=out['clear'+str(a)+'soft'+str(u)]
  row['n']+=1;row['fail_saved']+=f-v
  grade=g['br'][j]
  def wins(b):
   i=grade['qs'].index(b['opts'][b['held']]);return sum(z[i][2] for z in grade['panels'][2])
  row['escape_added']+=wins(s)-wins(b)
  for d in g['soft_cf']:
   if d['e']==j:row['D-F']+=d['now']-d['ask']
print(json.dumps(out,indent=1))