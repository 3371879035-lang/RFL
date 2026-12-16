import sys,json
from pathlib import Path
import numpy as np
from collections import Counter
def get(f):return json.loads(Path(f+'.json').read_bytes())
R=get('RESULTS')
Z=get('mechanism');G=get('mg');c=Counter();winners=[]
for x,y in zip(Z,G):
 if not x['donor'] or x['entry']['y'][2]:continue
 f=x['branch']['full']['free']['q'];a=x['trial'];o=x['b'];t=x['truth'];e=x['event'];co=f[-1]>=0
 evt=bool(e and x['first_div'][0]>=0 and not t['y'][2] and t['at']<0 and t['n']>e[0]+8)
 c['second_coverage']+=len(x['extra']);c['switches_offered']+=any(q[2]>=40 for q in x['extra'])
 c['switch_chosen']+=int(f[9]>=40)
 c['full_first']+=f==a;c['full_base']+=f==o;c['full_alt']+=f!=o and f!=a and not co
 c['first_'+str(a[6])]+=1;c['repair_combo']+=int(evt and co)
 c['repair_offer']+=int(evt and len(x['branch']['full']['menu'])>len(x['qs']))
 for p in y['data']:
  p={tuple(q):u for q,u in p};O,A,F=[p[tuple(q)] for q in (o,a,f)]
  c['first_win']+=A['y'][2];c['first_rescue']+=int(A['y'][2] and not O['y'][2]);c['damage']+=int(O['y'][2] and not F['y'][2])
  rp=evt and not O['y'][2] and O['at']>=0 and not A['y'][2] and A['vs0']>=0 and A['at']<0 and A['n']>O['at']+8
  if rp:
   c['repeat_fix']+=1;c['repeat_fix_win']+=F['y'][2];c['any_ab']+=any(q[-1]>=0 and b['y'][2] for q,b in p.items());c['chosen_dual']+=co and F['vsA']>=0 and F['vsB']>=0
  if co:
   B=p[tuple(o[:4]+f[7:]+[-1]*3)]
   if not any(i['y'][2] for i in (O,A,B)) and F['y'][2]:winners.append([x['r']%1000,evt,rp,B['vs0'],F['vsA'],F['vsB']])
del G,Z
ms=get('memory');ts=get('tg');memo=[];cases=[]
for j in range(8):
 s=Counter()
 for x,y in zip(ms,ts):
  a,b=x['br'][j];t=y['br'][j];val=np.array(t['panels'])[2,:,:,2].sum(0)
  for i,h in enumerate((a,b)):
   end=h['opts'][h['held']];s[str(i)+'_hit']+=int(val[t['qs'].index(end)])
  s['diff']+=int(a['opts'][a['held']]!=b['opts'][b['held']])
  if a['frozen']:
   k=a['frozen'][1]
   s['both_available']+=bool(a['strata'])
   s['selected']+=k==a['held']
   s['old_exercised']+=any(l['i']==a['old'] and l['left']>=256 and l['k']!='entry' for l in a['log'])
   s['new_exercised']+=any(l['i']==k and l['left']>=256 and l['k']!='entry' for l in a['log'])
   s['significant']+=a['joint']>=.95
  if a['commit']:cases.append([x['r'],j,a['joint'],a['old'],a['held'],int(val[t['qs'].index(a['opts'][a['held']])]-val[t['qs'].index(a['opts'][a['old']])])])
 memo.append(s)
del ms,ts
flows=get('streams');sg=get('sg');C=[]
for i in [0,1,4,5]:
 d=Counter();pred=[];diff=0
 for x,y in zip(flows,sg):
  diff+=int(x['arms'][0]!=x['arms'][i])
  for j,b in enumerate(x['arms'][i]):
   for l in b['log']:
    if not l.get('decision'):continue
    q=l['decision'];v=q['value'];d['opportunities']+=1;pred.append(v)
    d['mu_positive']+=v[0]>0;d['net_positive']+=v[2]>0;d['challenger_combo']+=b['opts'][q['candidate']][-1]>=0
    d['paid_hp']+=l['k']=='probe' and bool(y['pressure'][j]);d['paid']+=l['k']=='probe'
  d['same_as_full']+=int(x['arms'][0]==x['arms'][i])
 C.append([i,d,np.quantile(pred,[.5,.9,.99,1],axis=0).tolist()])
N=get('netval');P=[q for u in N for q in u['pairs']];Y=np.array([p['now']-p['ask'] for p in P]);mu=np.array([p['value'][0] for p in P])
net=dict(neg=int(sum(Y<0)),pos=int(sum(Y>0)),flat=int(sum(Y==0)),mu_positive=int(sum(mu>0)),mu_positive_mean=float(Y[mu>0].mean()) if (mu>0).any() else None)
print(json.dumps(dict(mechanism=c,witness=winners,memory=memo,writes=cases,flow=C,net=net),ensure_ascii=False))
