"""Exploration only; run after the frozen audit. No simulation or training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit477 import *
z=read('mechanism');g=read('mg');c=Counter();which=[]
for x,y in zip(z,g):
 if not x['donor'] or x['entry']['y'][2]:continue
 f=x['branch']['full']['free']['q'];a=x['trial'];o=x['b'];t=x['truth'];e=x['event'];co=f[-1]>=0
 evt=bool(e and x['first_div'][0]>=0 and not t['y'][2] and t['at']<0 and t['n']>e[0]+8)
 c['full_uses_first']+=f==a;c['full_base']+=f==o;c['full_alt']+=f!=o and f!=a and not co
 c['first_'+str(a[6])]+=1;c['repair_combo']+=int(evt and co)
 c['repair_offer']+=int(evt and len(x['branch']['full']['menu'])>len(x['qs']))
 c['empty']+=int(not x['i'])
 c['ranking']=c['ranking']+int(x['branch']['full']['common']['q']!=x['branch']['summary']['common']['q'])
 for p in y['data']:
  p={tuple(q):u for q,u in p};O,A,F=[p[tuple(q)] for q in (o,a,f)]
  c['first_win']+=A['y'][2];c['first_rescue']+=int(A['y'][2] and not O['y'][2]);c['damage']+=int(O['y'][2] and not F['y'][2])
  rp=evt and not O['y'][2] and O['at']>=0 and not A['y'][2] and A['vs0']>=0 and A['at']<0 and A['n']>O['at']+8
  c['recur']+=int(evt and not O['y'][2] and O['at']>=0)
  c['repeat_fix']+=rp;c['repeat_fix_win']+=int(rp and F['y'][2])
  if co:
   B=p[tuple(o[:4]+f[7:]+[-1]*3)]
   if not any(i['y'][2] for i in (O,A,B)) and F['y'][2]:which.append((x['r']%1000,evt,rp,B['vs0'],F['vsA'],F['vsB']))
print('mech',c,which)
ms=read('memory');ts=read('tg')
for j in range(6):
 s=Counter()
 for x,y in zip(ms,ts):
  a,b=x['br'][j]
  t=y['br'][j];val=np.array(t['panels'])[2,:,:,2].sum(0)
  for i,h in enumerate((a,b)):
   end=h['opts'][h['held']];s[str(i)+'_hit']+=int(val[t['qs'].index(end)])
  s['diff']+=int(a['opts'][a['held']]!=b['opts'][b['held']])
  s['noOld']+=int(not any(k['i']==a['old'] and k['y'] and k['left']>=256 for k in a['log']))
  s['changed']+=a['old']!=a['held']
 print(j,s)
for role in range(2):
 c=Counter()
 for x in read('streams'):
  for j,b in enumerate(x['arms'][role]):
   for u in b['log']:
    c['complete']+=u['y']!=None
    if u['k']=='probe':
     c['cost']+=u['n']
     if u['y']!=None:
      c['probes']+=1;c['failed']+=not u['y'][2];c['noop']+=u['rh']<0
      c['inherited']+=u['inherit']>0
   c['repeated_contrast']+=len(b['strata'])>=2
 print(role,c)

from audit477 import *
z=read('mechanism');g=read('mg');c=Counter();rps=[];acts=[];rows=[]
for x,y in zip(z,g):
 if not x['donor'] or x['entry']['y'][2]:continue
 f=x['branch']['full']['free']['q'];a=x['trial'];o=x['b'];t=x['truth'];e=x['event'];co=f[-1]>=0
 evt=bool(e and x['first_div'][0]>=0 and not t['y'][2] and t['at']<0 and t['n']>e[0]+8)
 for p in y['data']:
  p={tuple(q):u for q,u in p};O,A,F=[p[tuple(q)] for q in (o,a,f)]
  if A['vs0']>=0 and O['at']>=0:rps.append((x['repair'],int(A['at']<0 and A['n']>O['at']+8)))
  acts.append((x['act'],A['vs0']>=0))
  rp=evt and not O['y'][2] and O['at']>=0 and not A['y'][2] and A['vs0']>=0 and A['at']<0 and A['n']>O['at']+8
  if rp:
   c['at_least_one_escape']+=any(t['y'][2] for t in p.values())
   c['any_combo']+=any(t['y'][2] and q[-1]>=0 for q,t in p.items())
   c['dual']+=int(co and F['vsA']>=0 and F['vsB']>=0)
   c['Bactive']+=int(co and p[tuple(o[:4]+f[7:]+[-1]*3)]['vs0']>=0)
   for k in x['branch']:
    c[k]+=p[tuple(x['branch'][k]['free']['q'])]['y'][2]
  for k in ['summary','wrong','sealed']:
   h=p[tuple(x['branch'][k]['free']['q'])]
   c[k+'_full_only']+=int(not O['y'][2] and F['y'][2] and not h['y'][2])
   c[k+'_other_only']+=int(not O['y'][2] and h['y'][2] and not F['y'][2])
print(c)
for dat in [rps,acts]:
 a,b=np.array(dat).T;print(len(dat),a.mean(),b.sum(),b.mean(),b.var(),np.mean((a-b)**2))
for x,g in zip(read('memory'),read('tg')):
 for i,(a,b) in enumerate(x['br']):
  if a['commit']:
   t=g['br'][i];w=np.array(t['panels'])[:,:,:,2].sum(1);print(x['r']%1000,i,a['sk'],a['strata'],a['joint'],w[:,[t['qs'].index(a['opts'][j]) for j in [a['old'],a['held']]]])
for role in [0,1]:
 c=Counter()
 for x in read('streams'):
  for b in x['arms'][role]:
   for a in b['log']:
    if a['k']=='probe' and a['y']:
     first=b['groups'][a['i']]
     c['probe30']+=a['i']==0
     c['probe_combo']+=b['opts'][a['i']][9]>=0
     c['probe_inherit']+=a['inherit']>0
     c['cost_fail_inherit']+=int(a['inherit']>0 and not a['y'][2])
     c['probe_nominal']+=int(a['i']!=0 and a['rh']<0)
 print(role,c)