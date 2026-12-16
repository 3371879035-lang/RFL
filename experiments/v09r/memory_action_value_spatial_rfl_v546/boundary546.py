"""After-stop descriptive diagnostics. No new policy calls, fitting, roots or grading."""
from audit546 import *
from collections import defaultdict
out=Path('dev');groups=defaultdict(lambda:defaultdict(list))
def add(k,x):
 for l in ('all',mm):groups[l][k].append(float(x))
for row,y in zip(gz(out/'commit0.gz'),gz(out/'grade0.gz'),strict=True):
 if 'p' not in row:continue
 mm='held' if row['r']%2==0 else 'familiar'
 p=row['p'];v=np.array(y['Y']);score=v.sum(1);d,r,b=np.array(row['unseen_triplet']).T
 price=d*r*(2*b-1)
 raw,summary,g0,g1=np.mean(row['gates'],axis=0).T
 add('g_summary',g0.mean());add('g_process',g1.mean())
 for kind,est in [('pre_shrink',np.array(row['pre_shrink'])),('ungated',raw),('gated',np.array(row['direct'])),('selected',np.array(p['full'])),('summary_branch',summary)]:
  for tag,ref in [('Pre',p['pre']),('Summary',p['summary'])]:
   shift=est-np.array(ref);shift-=shift.mean()
   add(kind+'_'+tag+'_aligned',2*np.mean(shift*(v.mean(1)-ref)))
   add(kind+'_'+tag+'_cost',np.mean(shift**2))
   add(kind+'_'+tag+'_net',np.var(v.mean(1)-ref)-np.var(v.mean(1)-est))
  add(kind+'_top',score[est.argmax()])
 j=int(np.argmax(p['full']));u=int(np.argmax(p['pre']));t=int(price.argmax())
 a=np.array(y['a'])[:,2];comp=a.sum()
 for k,idx in [('selected',j),('pre',u),('factorized',t)]:
  add(k+'_count',score[idx]);add(k+'_vs_A',score[idx]-comp)
  add(k+'_vs_Pre',score[idx]-score[u])
 add('full_vs_factorized',score[j]-score[t])
 add('any_better_than_pre',max(score)>score[u])
 add('tie_menu',np.ptp(score)==0)
 add('available_range',np.ptp(score)/len(a))
 add('heads_disagree',t!=j)
 if 'mismatch' in p:add('full_on_mismatch',score[j])
 if j!=u:
  outcome='post_escape' if row['a'][2][2] else 'post_capture'
  fired='trigger' if row['a'][5][0]>=0 else 'inactive'
  for name in (outcome,fired,'changed','factor_agrees' if price[j]>price[u] else 'factor_disagrees'):
   add(name+'_real',score[j]-score[u]);add(name+'_pred',(p['full'][j]-p['full'][u])*24)
  add('changed_ordinal',np.sign(score[j]-score[u]))
for row,y in zip(gz(out/'commit1.gz'),gz(out/'grade1.gz'),strict=True):
 mm='held' if row['r']%2==0 else 'familiar'
 if not all(sum(x)>=4 and sum(z)<=2 for x,z in y['evidence']):continue
 add('stable_old_trigger',max(row['stable'][1][5])>=0)
 add('changed_old_trigger',max(row['changed'][1][5])>=0)
 add('old_edited',row['old'][6]>=0)
 add('old_esc',sum(x[2] for x in y['old']))
 add('new_esc',sum(x[2] for x in y['changed']))
for i,(row,y) in enumerate(zip(gz(out/'commit2.gz'),gz(out/'grade2.gz'),strict=True)):
 mm='held' if i%2==0 else 'familiar'
 for k in 'rsdmxc':
  add(k+'_edited',sum(q[6]>=0 for q,tr in row[k]))
  add(k+'_c2',sum(q[9]>=0 for q,tr in row[k]))
for k in groups:
 groups[k]={n:ci(v) for n,v in groups[k].items()}
with open('boundary.json','x') as f:json.dump(groups,f,indent=2)
