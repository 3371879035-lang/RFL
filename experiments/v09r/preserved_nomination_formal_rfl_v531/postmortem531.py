"""Read-only accounting. No new candidates, physics or score tapes."""
from stats528 import *
from collections import Counter
def inspect():
 r=read('RESULTS.json');flow=r['stream']
 rows=read('chain_rows.json');data=[h for h in rows if h['r1']['local']]
 def summarize(group):
  ans={'n':len(group)}
  if group:
   for k in ['r0','r1']:
    subset=[b[k] for b in group]
    out={}
    for letter in 'NM':
     a=sum(np.array(x[letter]) for x in subset)
     out[letter]=dict(matrix=a,net=a[:,3].sum()-a[3].sum(),rescue=a[:3,3].sum(),harm=a[3,:3].sum())
    acc=sum(q['pick']>0 for q in subset)
    out.update(accept=acc,rejected_net=out['N']['net']-out['M']['net'],strict=sum(bool(q['hit']) for q in subset))
    ans[k]=out
  return ans
 groups=dict(all=data,changed=[h for h in data if h['r0']['j']!=h['r1']['j']],same=[h for h in data if h['r0']['j']==h['r1']['j']])
 for a in (1,2):groups['axis'+str(a)]=[h for h in data if h['r1']['axis']==a]
 for x in (0,1):
  for y in (0,1):
   groups[f'accept{x}{y}']=[h for h in data if int(h['r0']['pick']!=0)==x and int(h['r1']['pick']!=0)==y]
 md={k:summarize(g) for k,g in groups.items()}
 for k,g in md.items():
  if g['n']:print(k,g['n'],[(v,g[v]['accept'],g[v]['N']['net'],g[v]['M']['rescue'],g[v]['M']['harm'],g[v]['M']['net'],g[v]['rejected_net'],g[v]['strict']) for v in ['r0','r1']])
 mm={}
 for label in ('r1-s1','r1-r0'):
  mat=np.array(flow['comparisons'][label]['matrix'])
  m=mat[2]
  eff=m[:,2]-m[2,:]
  assert eff.sum()==flow['comparisons'][label]['rec_delta_by_code'][2]
  mm[label]=dict(matrix=m,into2minusout=eff)
  print(label,m,eff)
 return dict(groups=md,two=mm)
if __name__=='__main__':save('postmortem.json',inspect())
