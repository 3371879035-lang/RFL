"""Post-hoc ledger analysis only, no simulator or policy."""
from collections import Counter
from pathlib import Path
import numpy as np,json,hashlib
D=Path(__file__).resolve().parent.parent
def read(f):return json.loads((D/(f+'.json')).read_bytes())
def summaries(opts):
 vals=np.asarray([[o['pilot'],o['value'][2],o['value'][-1]] for o in opts])
 return dict(rows=len(opts),positive=(vals>0).sum(0).tolist(),quantiles=np.quantile(vals,[0,.5,1],0).tolist())
def chains():
 z=read('challenge');g=read('cg');status=Counter();strict=Counter();ids=[]
 for a,v in zip(z,g):
  c=a['check'];ev=c['diagnostic'];sel=c['after']['i'];i=c['i'];t=c['target']
  if ev:
   status[ev['status']]+=1;status['kept_'+ev['status']]+=sel==i
  for u in v['rows']:
   winners=[a['all'][j] for j,y,b,r,h,*_ in u['wins'] if not y and min(b,r,h)>=0]
   if not winners:continue
   outcomes=[a['menu'][k] in winners if k!=None else False for k in [t,i,sel]]
   if any(outcomes):ids.append([a['r'],outcomes,None if not ev else ev['status']])
   if a['all'][a['kept'][0]] in winners:strict['top1']+=1
 return dict(status=status,strict=strict,ids=ids,scores=summaries([a['check']['proposal'] for a in z if a['check']['proposal']]))
def mem():
 z=read('memory');g=read('tg');writes=[];cnt=Counter()
 for a,t in zip(z,g):
  for i,(b,_) in enumerate(a['br']):
   if b['strata']:cnt['layers'+str(len(b['strata']))]+=1
   if b['joint']<.95:continue
   q=t['br'][i]['qs'];win=np.array(t['br'][i]['panels'])[2,:,:,2].sum(0)
   def score(k):
    opt=b['opts'][k]
    return int(win[q.index(opt)]) if opt in q else None
   writes.append([a['r'],i,b['opts'][b['old']][6],b['opts'][b['held']][6],len(b['strata']),b['joint'],score(b['old']),score(b['held']),b['commit']])
 return dict(writes=writes,counts=cnt)
def stream():
 z=read('streams');v=[u['decision'] for a in z for b in a['arms'][0] for u in b['log'] if u.get('decision')]
 return summaries(v)
def arms():
 z=read('mechanism');p=read('mg');out={}
 for name in ['common','free','verified']:
  c=Counter()
  for a,l in zip(z,p):
   if a['donor']==None or a['entry']['y'][2]:continue
   b=a['branch'];f=b['full'][name]['q']
   for mode in ['wrong','summary','sealed']:
    r=b[mode][name]['q']
    c[mode+'_different']+=r!=f
    for tab in l['data']:
     def win(q):return next(z['y'][2] and z['vs0']>=0 for w,z in tab if w==q)
     if not win(a['b']) and not next(z['y'][2] for w,z in tab if w==a['b']):
      c[mode+'_fullonly']+=int(win(f) and not win(r));c[mode+'_otheronly']+=int(win(r) and not win(f))
  out[name]=c
 return out
d=D.parent/'policy_voi_synergy_rfl_v483';original=json.loads((D/'old.sha').read_bytes())
assert all(hashlib.sha256((d/k).read_bytes()).hexdigest()==v for k,v in original.items())
print(json.dumps(dict(unchanged=len(original),chains=chains(),arms=arms(),memory=mem(),streams=stream()),indent=2))
