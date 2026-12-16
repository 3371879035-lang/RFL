"""After-stop descriptive contrasts on T only. No simulation, model, or gate changes."""
from audit509 import read,raw,sha,ci,save
from collections import Counter
import numpy as np,json
assert read('gateT.json')['report']==read('RESULTS.json')['T']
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
views=c['views']; assert len(views)==len(post)
result['mean_gate']=np.mean([r["gate"] for r in views],0)
v={}
for k in ['summary','proc','full']:
 u=[z[k] for z in views]
 v[k]=dict(brier=np.mean([x['brier'] for x in u],0),strict=sum(x['strict']>0 for x in u),tapes=sum(x['strict'] for x in u),gain=sum(x['gain'] for x in u))
result['view_Internal_not_external']=v
result['full_vs_summary_head_ci']=[ci([z['summary']['brier'][b]-z['full']['brier'][b] for z in views]) for b in range(2)]
result['auxiliary_only_roots']=sum(z['support_wins']>0 for z in views)
result['actual_band_net_vs_A']=Counter()
result['lost']={};result['by_nomination']={}
sets={j:Counter() for j in ['slots','nominee','full','summary','ref']}
split_rows=[]
for h,proof in zip(raw('T.cover'),raw('T.cgrade'),strict=True):
 if not proof:continue
 k=h['r'];p=post[k];term=h['terminal'];rows=np.array([u['menu_bits'] for u in proof])
 Y=(rows==3).sum(0);A=Y[0]
 a,b=term['j'],term['sinfo']['j']
 p1=term['pick'];p2=term['summary']
 label=('same' if a==b else 'different')+'_nomination'
 result['by_nomination'].setdefault(label,Counter()).update(n=1,forced=int(Y[a]-Y[b]),accepted=int(Y[p1]-Y[p2]),changed=int(p1!=p2))
 for name,ids in [('slots',range(3,16,2)),('nominee',[a]),('full',[p1]),('summary',[p2]),('ref',[term['ref']])]:
  ids=[j for j in ids if j>=3 and j%2]
  seen=Counter()
  for j in ids:
   which=h['coverage'][j//2-1]
   events=[which in u['wins'].get(0,[]) for u in proof]
   D,R=sum(events[:16]),sum(events[16:])
   gain=(rows[:,j]==3).astype(int)-(rows[:,0]==3).astype(int)
   N=int(gain[16:].sum())
   if D or R:
    split_rows.append(dict(root=k,arm=name,index=j,D=D,R=R,confirm_net=N,net=int(gain.sum())))
   tags={'any':D+R>0,'D':D>0,'R':R>0,'DR':D>0 and R>0,'pos':D>0 and N>0,'neg':D>0 and N<0,'tie':D>0 and N==0,
      'repeat_pos':D>0 and N>0 and R>0,'all_gain':D+R>0 and gain.sum()>0,'all_loss':D+R>0 and gain.sum()<0}
   for key,ok in tags.items():
    if ok:seen[key]+=1
  for key,n in seen.items():
   sets[name][key+'_roots']+=1;sets[name][key+'_slots']+=n
 if not d[k]['cover']:continue
 hits=sorted(set(3+2*i for u in proof for i,j in enumerate(h['coverage']) if j in u['wins'].get(0,[])))
 assert (a in hits)==bool(p['strict'])
 gain=int(max(Y[i] for i in hits)-A);excess=int(max(Y[i] for i in hits)-Y[p1])
 result['actual_band_net_vs_A'].update(['positive' if gain>0 else 'negative' if gain<0 else 'tie'])
 if k in miss:
  result['lost'][str(k)]=dict(best_strict_vs_A=gain,best_strict_vs_selected=excess,
       challenger_vs_A=int(Y[a]-A),selected_vs_A=int(Y[p1]-A),
       challenger_kind=('AB' if a>=3 and a%2 else 'O' if a==1 else 'B'),
       best_slot=min(hits)//2)
result['missed_counts']=dict(kinds=Counter(x['challenger_kind'] for x in result['lost'].values()),
 beats_A=sum(x['best_strict_vs_A']>0 for x in result['lost'].values()),
 beats_selected=sum(x['best_strict_vs_selected']>0 for x in result['lost'].values()))
result['split_tapes']=sets
result['witness_detail']=split_rows
assert sets['full']['any_roots']==len(hit)
result['hash']=sha('RESULTS.json')
save('diagnosis.json',result)
print(json.dumps({k:y for k,y in result.items() if k not in ('hit','missed','lost','witness_detail')},default=lambda t:t.tolist()))

