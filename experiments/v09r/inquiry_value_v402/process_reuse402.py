"""Post-hoc read of the factual blind audit: do paired actual public observations recur under fresh disturbances? No new rollout or training."""
import json,gzip,sys,numpy as np
from pathlib import Path
from collections import defaultdict
P=Path(__file__).resolve().parent
def cmp(x,y):
 # Exclude submitted, delivered and nominal actions. Compare only the 9 observed state values on shared ticks AFTER the first possible intervention.
 a=x[9][5:];b=y[9][5:];n=min(len(a),len(b))
 if not n:return None
 diff=np.asarray([v[0]!=w[0] for v,w in zip(a,b)],bool);return [float(diff.any()),float(diff.mean())]
def key(r):
 a,b=r['pair'];m=r['menu'];return tuple((m[s][0],m[s][1] if isinstance(m[s][1],int) else 'induced') for s in (a,b))
def main():
 root=P/'rcpt_main1';r=[]
 for d in sorted(root.glob('[0-7]/*_blind')):
  i=int(d.parent.name);raw=defaultdict(dict)
  with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
   for z in map(json.loads,f):
    if z[2]=='episode':raw[z[0]][z[3]]=z
  for k in 'UT':
   ev=raw[k]
   for z in json.loads((d/(k+'_records.json')).read_bytes()):
    if 'pair' not in z or z['dy']!=0:continue
    l,ri=z['first'][1:];a,b=z['pair'];first=cmp(ev[l],ev[ri]);held=[cmp(ev[t[a+1]],ev[t[b+1]]) for t in z['ids']]
    if first is None or any(v is None for v in held):continue
    r.append(dict(i=i,k=k,root=z['rt'],pair=key(z),goal=z['g'],first=first,held=held,matched=None))
 groups=defaultdict(list)
 for v in r:groups[v['i'],v['k'],v['goal'],v['pair']].append(v)
 for group in groups.values():
  if len(group)<3:continue
  x=np.array([v['first'] for v in group]);G=np.array([np.mean(v['held'],0) for v in group]);allerr=(x[None,:,:]-G[:,None,:])**2;ours=(x-G)**2;other=(allerr.sum(1)-ours)/(len(x)-1)
  for v,ms,mo in zip(group,ours,other):v['matched']=[ms.tolist(),mo.tolist(),len(group)]
 used=[v for v in r if v['matched'] is not None];v1=[v for v in r if v['first'][0]];v0=[v for v in r if not v['first'][0]]
 stats=dict(description="Post-hoc, no training. Exact shared-tick divergence of public 9-dimensional state, excluding actions. Masked nominal/requests/delivered and unmatched terminal tail. Compare expected squared error using this versus uniformly some other case's first trial within identical source/track/goal/request pair and late policy types (not exact induced weights); groups of at least 3. Other cases' first observations, never their future. Not unique real-world causes, quality, or proof that these differences deserve retention.",zero_with_common_ticks=len(r),first_state_distinct=len(v1),first_state_identical=len(v0),future_diverges_given_first=[np.mean([np.mean(v['held'],0) for v in vv],0).tolist() for vv in (v1,v0)],recurs_ge3of4=sum(sum(y[0] for y in v['held'])>=3 for v in v1),matched_n=len(used),strata=sum(len(v)>=3 for v in groups.values()),mse_current_vs_matched_other=np.mean([v['matched'][:2] for v in used],0).tolist())
 out=P/'process_recurrence.json';out.write_text(json.dumps(stats,indent=2),encoding='utf8');print(stats)
if __name__=='__main__':main()

