"""Descriptive only; counts pooled over independent scoring tapes. Do not treat tapes as IID."""
from audit538 import *
correct={r['r']:r for r in read('actual_context538.json')}
from collections import Counter,defaultdict
from scipy.stats import ttest_rel
def dump(f,v):
 with open(f,'x',encoding='utf8') as file:json.dump(v,file,indent=2,allow_nan=False)
def compare_wire():
 wire=read('wire.json')
 stats={}
 for shift in (0,1):
  for k,part in enumerate(('held','familiar')):
   paired=[np.mean(r['paired'][shift],0) for r in wire['rows'][k::2] if r['paired'][shift]]
   c,o=np.array(paired).T
   stats[part+str(shift)]=dict(condition=float(c.mean()),coord=float(o.mean()),gain=ci(c-o),empty=128-len(c),
       adj=min(1.,float(ttest_rel(c,o,alternative='greater').pvalue)*4))
 return stats
def data(folder):
 F=Path(folder);hist=defaultdict(lambda:defaultdict(Counter));ex=defaultdict(dict)
 def pairs(j):return zip(gz(F/f'commit{j}.gz'),gz(F/f'grade{j}.gz'),strict=True)
 def count(group,d,b,q,trip=None):
  D=sum(d);n=len(d);assert len(b)==len(q)==n
  good=sum(y>x for x,y in zip(b,q));bad=sum(y<x for x,y in zip(b,q))
  assert all(e or x==y for x,y,e in zip(b,q,d))
  for k in ('all',mm):
   w=hist[k][group]
   w.update(cases=1,tapes=n,D=D,rescue=good,harm=bad,net=good-bad,
    equal_esc_vector=int(good+bad==0),no_divergence=int(D==0),
    changed_but_equal=int(D>0 and good+bad==0))
   if trip is not None:
    pd,pc,direction=trip
    w.update(pred_D=pd*n,pred_net=(2*direction-1)*pc*pd*n,pred_C=pc*D,pred_rescue=direction*(good+bad),div_sse=sum((pd-x)**2 for x in d))
  if good!=bad:
   side='gain' if good>bad else 'loss'
   if side not in ex[group] or abs(good-bad)>abs(ex[group][side]['net']):
    ex[group][side]=dict(root=root,N=n,D=D,save=good,harm=bad,net=good-bad)
 def esc(a):return [x[2] for x in a]
 for a,y in pairs(0):
  root=a['r'];mm='held' if root%2==0 else 'familiar'
  if 'a' not in a:continue
  o=a['o'];p=a['a'];new=a['q']
  partial=not o[2][2] and not p[2][2] and (p[1]>o[1] or any(p[2][i]>o[2][i] for i in (0,1)))
  g='success' if p[2][2] else 'partial' if partial else 'other'
  count(g,y['D'],esc(y['a']),esc(y['q']))
  count('all_final',y['D'],esc(y['a']),esc(y['q']))
  if p[0]!=new:
   v=a['triplet'][a['menu'].index(new)]
   for name in (g+'_revised','all_revised'):count(name,y['D'],esc(y['a']),esc(y['q']),v)
  if 'unseen' in a:
   for D,Y,u in zip(y['Du'],y['Y'],a['unseen_triplet'],strict=True):
    count('unseen',D,esc(y['a']),Y,u)
 for a,y in pairs(1):
  root=a['r'];mm='held' if root%2==0 else 'familiar'
  expired=all(sum(x)>=4 and sum(z)<=2 for x,z in y['evidence'])
  change=a['old']!=a['changed'][0]
  v=correct[root]['triplet'][a['changed'][2].index(a['changed'][0])]
  count('memory',y['D'],esc(y['old']),esc(y['changed']))
  if expired:
   count('expired',y['D'],esc(y['old']),esc(y['changed']))
   if change:count('expired_revised',y['D'],esc(y['old']),esc(y['changed']),v)
 for a,y in pairs(2):
  root=a['root'];mm='held' if root%2==0 else 'familiar'
  for j,(D,b,q) in enumerate(zip(y['D'],y['s'],y['r'],strict=True)):
   count('stream',D,b,q)
   count('initial' if not j else 'switch' if a['shifts'][j]!=a['shifts'][j-1] else 'stable',D,b,q)
 for v in hist.values():
  for z in v.values():
   z['P_D']=z['D']/z['tapes'];z['P_net']=z['net']/z['tapes']
   if z['D']:
    z['R']=z['rescue']/z['D'];z['B']=z['harm']/z['D']
    C=z['rescue']+z['harm'];z['C']=C;z['PC_D']=C/z['D'];z['Y_CD']=z['rescue']/C if C else None
    if 'pred_D' in z:z['predicted']=[z['pred_D']/z['tapes'],z['pred_C']/z['D'],z['pred_rescue']/C if C else None]
    assert abs(z['P_D']*(z['R']-z['B'])-z['P_net'])<1e-12
 return dict(groups=hist,examples=ex)
if __name__=='__main__':
 d={s:data(s) for s in ('dev','formal') if Path(s).is_dir()}
 dump('decomposition.json',dict(wire=compare_wire(),**d))
