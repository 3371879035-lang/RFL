"""After-stop descriptive contrasts on T only. No simulation, model, or gate changes."""
from audit503 import read,raw,sha,ci,save
from collections import Counter
import numpy as np
assert sha('RESULTS.json')=='a8f7998d94255c9611b9dfd130eae968ffc813527c9903e41157de1830c61268'
c=read('RESULTS.json')['T']['coverage']
d={x['root']:x for x in c['details']}
post={x['root']:x for x in c['post']['rows']}
flow={}
for f in raw("T.plan"):
 for arm in f:
  k=flow.setdefault(arm['name'],Counter())
  for b in arm['blocks']:
   log=b['log']
   for i,(q,v,paid) in enumerate(log):
    assert not paid
    k['rounds']+=1
    if i<2:continue
    old,h,_=log[i-2]; a,u,_=log[i-1]
    if old==() and h['bit']==0 and len(a)==1 and u['bit'] in (1,2) and h['executed']!=u['executed'] and sum(len(r['request']) for _,r,_ in log[i:])>=5:
     k['mixed']+=1
     k['A' if q==a else 'O' if not q else 'AB' if len(q)==2 else 'B']+=1
compare={'summary':{},'ordinary':{}}
x=[];split={};events={};miss=[];veto=[];hit=[]
for h,s in zip(raw('T.cover'),raw('T.cgrade'),strict=True):
 if not s:continue
 r=h['r'];z=d[r];t=h['terminal'];row=post[r];j=t['j'];M=t['menu'];q=M[j];assert t['pick'] in (0,j)
 use=t['pick']!=0; naive=row['p'][0]>row['p'][1]
 a=np.array([f['decisions']['pick'][1]['bit'] for f in s])
 u=np.array([f['challenger']['bit'] for f in s])
 win=int(((u==3)&(a!=3)).sum());cost=int(((u!=3)&(a==3)).sum())
 x.append([naive,use,win,cost,row['strict']])
 assert (win-cost)*use==z['wins'][1]-z['AO'][0]
 if z['cover'] and not row['strict']:miss.append(r)
 if row['strict']:
  (hit if use else veto).append([r,row['strict'],t['delta'],win-cost])
 sig='raw%d_post%d'%(naive,use)
 split.setdefault(sig,Counter()).update(n=1,rescue=win,harm=cost,strict_roots=int(row['strict']>0),strict=row['strict'])
 if use:
  e=events.setdefault(str(q[-1][0])+'->'+str(q[-1][-1]) if len(q)==2 else 'other',Counter())
  e.update(n=1,rescue=win,harm=cost,strict_roots=int(row['strict']>0))
  e.update('3to'+str(i) for i in u[(a==3)&(u!=3)])
 for arm in compare:
  other=t['sinfo'] if arm=='summary' else t['ordinary']
  keys=M if arm=='summary' else other['menu']
  chosen=keys[other['pick']]
  tag='same' if M[t['pick']]==chosen else 'full_only_leaves' if not other['pick'] else 'other_only_leaves' if not use else 'different_changes'
  gain=z['wins'][1]-z['swins' if arm=='summary' else 'ordinaryY']
  compare[arm].setdefault(tag,Counter()).update(n=1,net=gain,same_q=int(q==keys[other['j']]))
rawpos,accepted,rescue,harm,strict=np.array(x).T
inc=(accepted-rawpos)*(rescue-harm)
result=dict(ledger='T, post-audit descriptive only',flow=flow,split=split,events=events,compare=compare,
 rawpos_net=int(rawpos@(rescue-harm)),extra=ci(inc/32),missed=miss,veto=veto,hit=hit)
save('diagnosis.json',result)
print(result)
