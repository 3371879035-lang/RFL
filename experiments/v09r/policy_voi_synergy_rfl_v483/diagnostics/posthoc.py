"""Read-only after lock; descriptive diagnostics, not gate changes."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
D=Path(__file__).resolve().parent.parent
def read(p):return json.loads((D/(p+'.json')).read_bytes())
out={}
def challenge():
 w=read('challenge');g=read('cg');count=collections.Counter();egs=[]
 for a,z in zip(w,g):
  c=a['check'];m=a['menu'];b=c['before']['i'];f=c['after']['i'];q=c['i'];t=c['target']
  y=c['observed']['summary'][2]
  count['purchase_win' if c['paid'] else 'deploy_win']+=y
  count['tested_no_changed_action']+=int(c['paid'] and not c['observed']['local'])
  count['adopt_win']+=int(c['paid'] and q==f and y)
  count['primary_top1']+=int(c['paid'] and m[q]==a['all'][a['kept'][0]])
  for row in z['rows']:
   wins=[a['all'][j] for j,by,bo,ua,ub,away,avoid in row['wins'] if not by and min(bo,ua,ub)>=0]
   if not wins:continue
   if any(p in m for p in wins):
    for name,i in zip(['target','before','slot','after'],[t,b,q,f]):count[name]+=m[i] in wins
    count['paid_in_possible']+=c['paid']
    count['top1']+=a['all'][a['kept'][0]] in wins
    if m[q] in wins or m[b] in wins or m[t] in wins:
     egs.append([a['r'],int(c['paid']),y,c['observed']['local'],int(c['observed']['summary'][3]*256),[m[i] in wins for i in (t,b,q,f)],c['proposal']['value'][2]])
 return dict(count=count,rows=egs)
def memory():
 data=read('memory');tg=read('tg');writes=[];by=[];cnt=collections.Counter();ph=read('direct')['policy']
 for j in range(2,8):
  counts=collections.Counter()
  for x,g in zip(data,tg):
   arms=x['br'][j];a=arms[0];p=g['br'][j];menu=p['qs'];y=np.array(p['panels'])[2,:,:,2].sum(0)
   for k,b in enumerate(arms):
    counts['escape'+str(k)]+=int(y[menu.index(b['opts'][b['held']])])
    counts['fail'+str(k)]+=sum(l['y'] is not None and not l['y'][2] for l in b['log'])
    counts['investigate'+str(k)]+=sum(l['k']=='probe' for l in b['log'])
    counts['confirm'+str(k)]+=sum(l['k'] in ('review','verify') for l in b['log'])
   if j<7:
    for rec in a['log']:
     if rec['k']!='probe':continue
     dec=rec['decision'];vec=dec['x']
     def contribution(i):
      scale=ph['sd'][i];m=ph['center'][i]
      return ph['weights'][i]*(np.clip((vec[i]-m)/scale,-3,3)-np.clip(-m/scale,-3,3))
     cnt['probes']+=1
     cnt['crosses_if_shift_neutral']+=int(dec['value'][2]<=contribution(33)+contribution(48))
     cnt['crosses_if_exposure_neutral']+=int(dec['value'][2]<=contribution(-6))
     cnt['probe_cert']+=int(vec[-7]>0)
   if a['joint']>=.95:
    i=a['old'];u=a['frozen'][1];v=a['held']
    def score(k):
     q=a['opts'][k]
     return int(y[menu.index(q)]) if q in menu else None
    writes.append([x['r'],j,a['opts'][i][6],a['opts'][v][6],a['joint'],len(a['strata']),score(i),score(u),score(v),a['commit']])
   if a['commit']:
    for b,_ in x['br'][j+1:7]:
     cnt['later_stable']+=1;cnt['old_again']+=b['opts'][b['old']][6]>=0
     cnt['use']+=b['old']==b['held']
   if a['strata']:
    cnt['multi' if len(a['strata'])>1 else 'one']+=1
    cnt['held']+=a['frozen'][1]==a['held']
    cnt['joint_80']+=a['joint']>=.80
    cnt['joint_90']+=a['joint']>=.90
  by.append(counts)
 return dict(writes=writes,by=by,cnt=cnt)
def streams():
 s=read('streams');g=read('sg');costs=[];sub=collections.defaultdict(list);exposure=[]
 for a,b in zip(s,g):
  for u in b['cf']:
   x=u['x'];key='combo' if u['combo'] else 'single'
   sub[key].append([u['value'][2],u['now']-u['ask']])
   sub['history' if x[-6]>0 else 'fresh'].append([u['value'][2],u['now']-u['ask']])
   exposure.append([x[-7],x[-6]])
  def fail(i):return sum(z['y'] is not None and not z['y'][2] for block in a['arms'][i] for z in block['log'])
  costs.append([a['r'],fail(0),fail(1),fail(5),sum(u['now']-u['ask'] for u in b['cf'])])
 v=np.array(costs,dtype=np.int64);net=v[:,3]-v[:,1];o=v[:,2]-v[:,1]
 return dict(sums={k:[len(rows),*np.sum(rows,axis=0).tolist()] for k,rows in sub.items()},max_same=max(abs(v[:,4])).item(),exposure=np.sum(np.asarray(exposure)>0,axis=0).tolist(),vs_ord_loo=[int(o.sum()-o.max()),int(o.sum()-o.min())],corr=np.corrcoef(net,v[:,4])[0,1],withheld=[costs[net.argmin()],costs[net.argmax()]])
out=dict(challenge=challenge(),memory=memory(),streams=streams())
old=D.parent/'causal_voi_synergy_rfl_v482'
f=json.loads((D/'old.sha').read_bytes())
assert all(hashlib.sha256((old/n).read_bytes()).hexdigest()==h for n,h in f.items())
out['old_files_verified']=len(f)
print(json.dumps(out))
