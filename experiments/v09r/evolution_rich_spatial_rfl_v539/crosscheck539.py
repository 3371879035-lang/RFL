"""Extra independent checks from original raw data. No divergence or repair data used."""
from audit539 import *
from collections import Counter
a,b,c=read('RESULTS.json')['dev']['panels']
out=Path('dev')
def pairs(j):return zip(gz(out/f'commit{j}.gz'),gz(out/f'grade{j}.gz'),strict=True)
metrics={k:[] for k in c['tests']}
def score(record,grades):
 capture=[];recur=[]
 for q,log in record:
  complete=[r[2] for r in log if r[2] is not None]
  capture.append(sum(t[-1]==0 for t in complete))
  recur.append(sum(t[0]==complete[0][0] and t[-1]==0 for t in complete[1:]) if not complete[0][-1] else 0)
 streak=0;elapsed=9216
 for i,chunk in enumerate(grades):
  streak=streak+1 if sum(chunk)>=8 else 0
  if streak==3:elapsed=1024*(1+i);break
 return np.array([sum(capture),sum(capture[:2]),-sum(map(sum,grades)),elapsed,sum(recur)])
for row,g in pairs(2):
 R,S,M=[score(row[k],g[k]) for k in 'rsm']
 for key,value in zip(('s_fail','s_early','s_esc','s_time','s_repeat','m_fail'),[*list(S-R),M[0]-R[0]]):
  metrics[key].append(value)
for k,l in metrics.items():assert c['tests'][k]==endpoint(l,512,6)
counts=Counter()
for row,g in pairs(1):
 e=np.array(g['evidence']).sum(2)
 if min(e[:,0])<4:continue
 counts['old_valid']+=1
 if row['stable'][1][2][2]==0:
  counts['stable_initial_capture']+=1
  counts['stable_withdraw_after_capture']+=int(row['stable'][0]!=row['old'])
 if min(e[:,1])>=4:
  counts['changed_retained']+=1
  if not row['changed'][1][2][2]:counts['A']+=1
print(counts)
print('All six primary stream estimates and tests reproduced without D')
print({k:round(c['diagnostics'][k]['total']) for k in ['d_fail','d_esc','c_fail']})
print(c['diagnostics']['carry_S_fail'])
print({k:v['p_adj'] for p in (a,b,c) for k,v in p['tests'].items() if v['passed']})
