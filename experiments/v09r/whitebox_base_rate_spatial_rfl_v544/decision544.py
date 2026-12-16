"""Post-seal only. Evaluate low-success forecast and fixed-menu acceptance separately."""
from audit544 import *
from collections import defaultdict,Counter
def analyze(path):
 stats=defaultdict(lambda:defaultdict(list));ledger=[]
 for r,y in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  strict=all(sum(u)>=4 and sum(v)<=2 for u,v in y['evidence'])
  stable_good=all(sum(u)>=4 for u,v in y['evidence'])
  for j,name in enumerate(['stable','changed']):
   low=int(all(sum(e[j])<=2 for e in y['evidence']))
   pin,protected=r[name+'_invalid'];benefit=r.get(name+'_profit',0)
   act=int(r[name][0]!=r['old'])
   block=int(protected and pin<=.5);net=int(benefit>0)
   row=dict(pin=pin,protected=int(protected),low=low,switch=act,net=net,guard=block,blocked=block*net)
   if j:
    g=r['changed_nom'];q=y['options'];c=np.array([sum(e['confirm']) for e in q]);gain=int(c[g]-c[0])
    row.update(benefit=benefit*16,nom=gain,profitable_only=gain*net,actual=gain*act,
      veto_gain=-gain*block*net,blocked_winner=block*net*(gain>0),blocked_loser=block*net*(gain<0),
      true_low=int(sum(e[2] for e in y['old'][:12])<=3))
   for group,flag in [('all',True),('protected',protected),('strict',strict),('strict_protected',strict and protected),('strict_unprotected',strict and not protected),
      ('stable_good',stable_good),('failed',strict and not r['stable'][1][2][2] and not r['changed'][1][2][2])]:
    if flag:
     for k,v in row.items():stats[group+'_'+name][k].append(v)
   ledger.append(dict(root=r['r'],name=name,strict=strict,**row))
  if 'matched' in r and strict:
   p,q=r['matched_state'];u,v=r['matched']
   for k,val in dict(prior=p[1],pin_old=p[0],pin_new=q[0],shift=q[0]-p[0],guard_old=p[0]<=.5 and p[1],guard_new=q[0]<=.5 and q[1],switch_old=u[0]!=r['old'],switch_new=v[0]!=r['old']).items():
    stats['extended'][k].append(val)
 # Paired shortcut comparison vs x and s, sign positive means first beats second.
 for r,y in zip(gz(path/'commit2.gz'),gz(path/'grade2.gz'),strict=True):
  for mode in ['reset','carry']:
   z={a:globals()['stats'](r,y,a if mode=='reset' else 'carry_'+a.upper()) for a in 'rsdx'}
   for a,b in ['rs','rx','xs','rd']:
    for k in ('fail','early','esc','time','repeat','stable','switch'):
     stats[mode+'_'+a+b][k].append((z[a][k]-z[b][k])*(1 if k=='esc' else -1))
 return dict(metrics={g:{k:ci(v) for k,v in h.items()} for g,h in stats.items()},ledger=ledger)
with open('decision.json','x') as f:json.dump({p:analyze(Path(p)) for p in ['dev','formal'] if Path(p).exists()},f,indent=1)
