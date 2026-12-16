"""Read-only paired diagnostics. No imported environment, no choices or scoring."""
from explain534 import compute,raw,load,paired
from pathlib import Path
import numpy as np,json
from collections import Counter
def stratum(rows,arm):
 a=[b[arm] for b in rows]
 if not a:return dict(n=0)
 inc=np.array([x['F']-x['A'] for x in a])
 return dict(n=len(a),A=sum(x['A'] for x in a),F=sum(x['F'] for x in a),gain=inc.sum(),rescue=sum(x['rescue'] for x in a),harm=sum(x['harm'] for x in a),delta=paired(inc/32) if len(a)>1 else None,
             choices=dict(Counter(x['choice'] for x in a)),strict=sum(bool(x['hit']) for x in a))
def detail(g):
 v=g['end2end'];rows=v['details']
 out={}
 for arm in 'rsd':
  cells=[stratum([b for b in rows if b[arm]['bit'].bit_count()==j],arm) for j in range(3)]
  assert sum(c.get('F',0) for c in cells)==v['arms'][arm]['F']
  out[arm]=cells
 for a in 'sd':
  out['vs_'+a]={}
  for m in (True,False):
   group=[r for r in rows if r['same_'+a]==m]
   if len(group)>1:out['vs_'+a]['same' if m else 'diff']={k:paired([(r['r'][k]-r[a][k])/32 for r in group]) for k in ['A','F']}
  out['vs_'+a]['by_r_feedback']=[]
  for j in range(3):
   group=[r for r in rows if r['r']['bit'].bit_count()==j]
   out['vs_'+a]['by_r_feedback'].append({k:sum(r['r'][k]-r[a][k] for r in group) for k in ['A','F']})
 return out
def review(folder):
 d=Path(folder);v=load(d/('development.json' if folder=='dev' else 'RESULTS.json'))
 r=compute(d)
 r['training']=[load(d/('rep'+str(i))/'scope.audit')['loop'] for i in (1,2,3)]
 r['fixed_nominee']=load(d/'active/nom.json')
 for tag in ('T','C'):
  if tag in v:r[tag]['by_state']=detail(v[tag]['coverage' if tag=='T' else 'chain'])
 for tag in ('B','stream'):
  if tag not in r:continue
  e=r[tag];m=np.array(e['matrices'])
  def axes(M):
   z=M.sum(1)-M.sum(0)
   return dict(dual=-z[3],damage=z[0]+z[1],late=z[0]+z[2],double_loss=z[0])
  e['corrected_axes']={k:axes(M) for k,M in [('all',m.sum(0)),('repeat',m[:3].sum(0))]}
  row=v['B'] if tag=='B' else v['C']['stream']
  assert e['corrected_axes']['all']['dual']==row['arms']['rfl']['win']-row['arms']['strong']['win']
  assert sum(e['code_delta'])==row['arms']['strong']['rec']-row['arms']['rfl']['rec']
 return r
if __name__=='__main__':
 a=json.dumps({k:review(k) for k in ['dev','formal']},default=lambda x:x.tolist(),allow_nan=False,indent=1)
 p=Path('diagnostics.json')
 if p.exists():assert json.loads(a)==load(p)
 else:p.open('x',encoding='utf8').write(a)
