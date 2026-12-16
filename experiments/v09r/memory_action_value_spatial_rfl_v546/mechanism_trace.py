"""Frozen evidence audit. Diagnostic subgroups are not independent endpoints."""
from audit546 import *
from collections import defaultdict
prior=Path('../conditional_rescue_rank_spatial_rfl_v545/dev')
def summarize(path):
 by=defaultdict(list)
 for a,b in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  q=a['old']; h=[u for u in a['warm'] if u[2]!=None][-9:]
  seen=[u[2][2] for u in h if u[0]==q]
  prior=a['changed_invalid'][1]
  assert bool(sum(seen))==prior
  if not all(sum(x)>=4 and sum(z)<=2 for x,z in b['evidence']):continue
  m=a.get('changed_mem',{});Q=a['changed'][2]
  val=np.array([sum(j['confirm']) for j in b['options']]);val-=val[0]
  i=Q.index(a['changed'][0]);k=a['changed_nom']
  v=dict(escaped=int(a['changed'][1][2][2]),n=len(seen),prior=int(prior),sw=int(i!=0),stable_sw=int(a['stable'][0]!=q),nom=int(val[k]),final=int(val[i]))
  if m:
   o=m['O'];u=m['M']
   v.update(use=int(m['use']),disagree=int(o!=u),liveM=int(o!=u and m['use']),O=int(val[o]),M=int(val[u]),Mpred=m['gain']*16,refused=int((val[u]-val[o])*(not m['use'])),accepted=int((val[u]-val[o])*m['use']),reassign=int(i!=0 and i!=k))
  for name in ('all','verified' if prior else 'untried' if not seen else 'tried_no_win','stable_first_fail' if not a['stable'][1][2][2] else 'stable_first_escape','change_first_fail' if not v['escaped'] else 'change_first_escape'):
   by[name].append(v)
 return {k:{key:ci([d[key] for d in g]) for key in g[0]} for k,g in by.items()}
def hold_split():
 t=defaultdict(list);pred=defaultdict(list)
 for a,b in zip(gz('dev/commit0.gz'),gz('dev/grade0.gz'),strict=True):
  if a.get('challenge',{}).get('key')!='local1':continue
  y=np.array(b['hold_menu']);v=y.sum(1)
  p=np.array(a['base_rates']);j=a['challenge']['j'];b0=p[0,0]
  a0=v[0];actual=(y[j]>y[0]).sum();broken=(y[j]<y[0]).sum()
  trials=[]
  for i in [0,1]:
   d=y[:,i::2].sum(1);c=y[:,1-i::2].sum(1)
   trials.append([d.max()-d[0],c[d.argmax()]-c[0],d[j]-d[0],c[j]-c[0]])
  t['split'].append(np.sum(trials,0).tolist())
  t['base'].append([24*b0,a0,24*(1-b0)*p[j,1],int(actual),24*b0*p[j,2],int(broken),(24-a0)*p[j,1],a0*p[j,2],a['challenge']['profit']])
 z=np.array(t['base']);g=np.array(t['split'])
 return dict(first_half_selector=dict(zip(('same_tape_max','confirm','nom','nom2'),[ci(x) for x in g.T])),
   estimates={k:z[inds].sum(0).tolist() for k,inds in [('all',range(len(z))),('Q4',np.array_split(z[:,-1].argsort(),4)[3])]})
if __name__=='__main__':
 out=dict(v545=summarize(prior),v546=summarize(Path('dev')),hold=hold_split())
 Path('mechanism_trace.json').write_text(json.dumps(out,indent=1))
 for v in ['v545','v546']:
  for k,g in out[v].items():print(v,k,g['n']['n'],*[f'{i}:{round(g[i]["total"],1)}' for i in ['stable_sw','sw','M','O','final','liveM','disagree','refused','accepted','reassign'] if i in g])
 print(out['hold'])
