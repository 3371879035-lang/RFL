"""Descriptive only, written after STOP_PILOT. No new simulation, no selection."""
from stats528 import *
assert read('RESULTS.json')['status']=='STOP_PILOT'
meta=read('RESULTS.json')
rows=read('chain_rows.json')
def split(l):
 a=np.asarray([p['rr']['A']-p['ss']['A'] for p in l])
 return dict(n=len(l),first=int(a.sum()),wtl=[int((np.sign(a)==s).sum()) for s in [1,0,-1]],ci=ci(a/32) if len(a)>1 else None)
parts={}
for scope in ['bothLocal','sBroad','bothBroad','rBroad']:
 for same in (True,False):
  v=[u for u in rows if not u['same_A'] and u['same_move']==same and ('bothBroad' if u['r_broad'] and u['s_broad'] else 'rBroad' if u['r_broad'] else 'sBroad' if u['s_broad'] else 'bothLocal')==scope]
  parts[scope+'_'+('same' if same else 'different')]=split(v)
assert sum(x['first'] for x in parts.values())==meta['chain']['all']['effects']['first']['net']
def bands(k):
 v=sorted([p for p in rows if not p['same_A']],key=lambda p:p[k])
 return [split([v[i] for i in ix]) for ix in np.array_split(np.arange(len(v)),4)]
ranking=dict(scope=parts,gaps={k:bands(k) for k in ['r_gap','s_gap']},rBroad=sum(p['r_broad'] for p in rows),sBroad=sum(p['s_broad'] for p in rows))
p=raw('stream.plan');g=raw('stream.grade')
cohorts={}
for i,key in enumerate(['00','10','01','11','clear','strong']):
 bins=np.zeros((512,3,4,4),int)
 axes=np.zeros((512,2),int)
 for h,(group,(grades,laws)) in enumerate(zip(p,g)):
  seen=set()
  for j,b in enumerate(group[i]['blocks']):
   a=b['log'][0][1]['bit'];w=grades[i,j]
   if a in seen and a!=3:
    flag=2 if laws[j]!=laws[j-1] else 1
    bins[h,flag,a]+=np.bincount(w,minlength=4)
    for t in (0,1):
     if not (a&(1<<t)):axes[h,t]+=sum((w&(1<<t))==0)
   seen.add(a)
 rec=bins.sum((1,2,3))
 assert int(np.trace(bins.sum((0,1))))==meta['stream'][key]['rec']
 assert int(rec.sum())==meta['stream'][key]['opp']
 if not i:baseline=bins;ax=axes
 diff=bins-baseline
 cohorts[key]=dict(same=diff[:,1].sum(0),changed=diff[:,2].sum(0),both=diff.sum((0,1)),delta_per_code=np.diag(diff.sum((0,1))),axis_delta=(axes-ax).sum(0),axes=[ci(x) for x in (axes-ax).T],eligible=int(rec.sum()),original=bins.sum((0,1)),summary=ci(np.trace(diff.sum(1),axis1=1,axis2=2)))
G=read('gradient.json')['records']
table={}
for arm in 'rsd':
 u=np.vstack([v for k,v in G.items() if k[0]==arm])
 table[arm]=dict(medians=np.median(u,0),relative=np.median(u[:,1]/u[:,0]),negative=np.sum(u[:,2]<0))
save('diagnosis.json',dict(ranking=ranking,rec=cohorts,gradient=table))
print(ranking)
for k,v in cohorts.items():print(k,v['eligible'],v['delta_per_code'],v['axis_delta'],v['both'].tolist())
