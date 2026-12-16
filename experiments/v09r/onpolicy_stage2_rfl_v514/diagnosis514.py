"""Exploratory only. No simulation, fitting or decision changes."""
from audit514 import *
from collections import Counter
r=read('RESULTS.json')
assert r['decision']=='STOP_T'
chain('T')
C=r['T']['coverage']
F=raw('T.plan')
d=np.array([sum(x['loss'] for x in s['blocks'])-sum(x['loss'] for x in a['blocks']) for a,s in F])
out=dict(flow=[int((d>0).sum()),int((d==0).sum()),int((d<0).sum())])
cases=raw('T.cover');proof=raw('T.cgrade')
rows=[]
for g,p in zip(cases,proof,strict=True):
 if not p:continue
 t=g['terminal'];u=t['ordinary'];assert len(p)==32
 row={'root':g['r'],'axis':g['receipt']['bit']}
 for key,a,field in [('rr',t,'menu_bits'),('rs',t['accessible'],'menu_bits'),('sr',t['reverse'],'other_bits'),('ss',u,'other_bits')]:
  y=np.array([v[field] for v in p])==3
  win=y.sum(axis=0)
  assert np.array_equal(y[:,a['pick']],[v['decisions'][dict(rr='pick',rs='accessible',sr='reverse',ss='ordinary')[key]][-1]['bit']==3 for v in p])
  row[key]=int(win[a['pick']]);row[key+'_nom']=int(win[a['j']])
  row[key+'_raw']=int(win[a['j']] if a['raw_gain']>0 else win[0])
  row[key+'_A']=int(win[0]);row[key+'_oracle']=int(win.max());row[key+'_accept']=int(a['pick']!=0)
  row[key+'_delta']=float(32*a['delta'])
 rmenu=t['menu'];smenu=u['menu']
 q=rmenu[t['pick']];b=smenu[u['pick']]
 row['pair']='same' if q==b else ('both' if b in rmenu and q in smenu else 'miss_s' if b not in rmenu and q in smenu else 'miss_r' if q not in smenu and b in rmenu else 'disjoint_choices')
 row['same_nom']=rmenu[t['j']]==smenu[u['j']]
 row['strict']=[701+j for j,v in enumerate(p) if len(q)==2 and g['second'][0].index(q) in v['wins'].get(0,[])]
 rows.append(row)
a=lambda k:np.array([x[k] for x in rows])
def sums(key):
 return {z:{'n':int((a(key)==z).sum()),'diff':int((a('rr')-a('ss'))[a(key)==z].sum())} for z in sorted(set(x[key] for x in rows))}
out.update(group={k:sums(k) for k in ('pair','same_nom','axis')},counts={k:int(a(k).sum()) for k in rows[0] if k.startswith(('rr','rs','sr','ss')) and 'delta' not in k})
inter=a('rr')-a('rs')-a('sr')+a('ss')
out['interaction']=dict(sum=inter.sum(),ci=ci(inter/32))
out['witnesses']=[(z['root'],z['strict'],z['rr']-z['rr_A']) for z in rows if z['strict']]
out['holdout_first']={}
for stage in ('cv','post'):
 h=raw(stage+'.history')
 out['holdout_first'][stage]={a0:dict(Counter(v['arms'][a0]['receipts'][0]['bit'] for v in h if 'arms' in v)) for a0 in 'rsd'}
print(out)
out['rows']=rows
save('diagnosis.json',out)
