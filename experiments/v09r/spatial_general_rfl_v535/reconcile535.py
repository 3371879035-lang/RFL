"""Feed the originally frozen audit535 statistical functions unmodified; no environment calls."""
from audit535 import *
from collections import Counter
o=Path('dev');res=read('RESULTS.json')['dev'];N=[768,512,512];base=17510000000000000
assert sha('audit535.py')==read('LOCK.json')['audit535.py']
check_training(o,base)
n=Counter()
for j,size in enumerate(N):
 path=o/f'commit{j}.gz';assert sha(path)==read(o/'SEAL.json')[path.name]
 scores=o/('grade2.resume.gz' if j==2 else f'grade{j}.gz')
 pairs=list(zip(gz(path),gz(scores),strict=True));assert len(pairs)==size
 for i,(a,y) in enumerate(pairs):
  if j==0:
   if 'p' not in a:continue
   p=a['p'];Y=np.array(y['Y'])
   n['menu_full_tie_counts']+=int(np.ptp(Y.sum(1))==0)
   n['menu_identical_tapes']+=int(np.all(Y==Y[0]))
   hit='fired' if a['a'][5][0]>=0 else 'not_fired'
   n[hit]+=1
   n[hit+'_net']+=int(Y[np.argmax(p['full'])].sum()-Y[np.argmax(p['pre'])].sum())
   for k in p:
    n[k+'_escape']+=int(Y[np.argmax(p[k])].sum())
   if 'mismatch' in p:n['on_matched']+=int(Y[np.argmax(p['full'])].sum())
  if j==1 and all(sum(x)>=4 and sum(z)<=2 for x,z in y['evidence']):
   n['expired']+=1
   for k in ('stable','changed'):
    n[k+'_expired_old_triggered']+=int(max(a[k][1][5])>=0)
    n[k+'_expired_old_caught']+=1-a[k][1][2][2]
    n[k+'_expired_old_contains_edit']+=int(a['old'][6]>=0)
   n['switched_but_equal_all_labels']+=int(a['old']!=a['changed'][0] and y['old']==y['changed'])
   n['switched_but_equal_esc_labels']+=int(a['old']!=a['changed'][0] and all(x[2]==z[2] for x,z in zip(y['old'],y['changed'])))
   for x,z in zip(y['old'],y['changed']):
    n['old_escape']+=x[2];n['new_escape']+=z[2]
    n['true_recovery']+=int(x[2]<z[2]);n['true_harm']+=int(x[2]>z[2])
  if j==2:
   assert y['root']==base+22*10**9+i and y['verified_blocks']==8
   for k in 'rsdmc':
    for q,tr in a[k]:
     n[k+'_commit_edit']+=int(q[6]>=0)
     n[k+'_commit_two']+=int(q[9]>=0)
     n[k+'_same_as_entry']+=int(q==tr[0][0])
     for before,after in zip(tr,tr[1:]):
      if not after[2]:continue
      if before[0]!=after[0]:
       n[k+'_change']+=1;n[k+'_change_new_triggered']+=int(max(after[5])>=0)
  else:assert a['r']==y['r']==base+(20+j)*10**9+i
 for subset,label in [(pairs,''),(pairs[::2],'held_out'),(pairs[1::2],'familiar')]:
  v=panel(j,subset,len(subset))
  ref=res['panels'][j] if not label else res['panels'][j]['maps'][label]
  for key in ('tests','diagnostics','counts'):assert v[key]==ref[key]
  if not label:assert plan(v['tests'],size)==res['plan'][j]
 print('ORIGINAL AUDIT535 MATCH',j,size)
if not Path('boundary.json').exists():
 with open('boundary.json','x') as f:json.dump(n,f,indent=2)
else:assert n==read('boundary.json')
print('matched primary gates, intervals, eligibility, power and subgroups')
