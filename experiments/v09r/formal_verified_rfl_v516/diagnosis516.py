"""Post-stop descriptive ledger only. Neither policies nor simulator. No further sampling."""
from audit516 import *
D=read("RESULTS.json");assert D['decision']=='STOP_T'
chain('T')
T=D['T'];rows=[]
for m,(lab,n) in zip(raw('T.transfer'),raw('T.grade'),strict=True):
 f=m['f'];p={k:v[f,2] for k,v in m['pred'].items()}
 y=lab[:,f,2].astype(float);j={k:int(v.argmax()) for k,v in p.items()}
 a=j['Full'];rec=m['receipt']['Full']
 x=dict(root=m['r'],entry=m['H']['bit'],receipt=rec['bit'],active=bool(rec['hits']),scores={k:int(y[:,l].sum()) for k,l in j.items()})
 if 'Mismatch' in j:
  b=j['Mismatch'];u=p['Full'];v=p['Mismatch'];w=y[:,a]-y[:,b]
  d=center(u-v);align=2*np.mean(d*center(y-v));move=np.mean(d*d)
  e=np.mean(center(y-v)**2,axis=1)-np.mean(center(y-u)**2,axis=1)
  assert abs(e.mean()-align+move)<1e-10
  x.update(sw=a!=b,law=m['z'],donor=m['attempts']['Mismatch'][1],
   relation=('same' if a==b else 'Full holds' if a==j['Pre'] else 'Mismatch holds' if b==j['Pre'] else 'both switch'),
   inner=('same' if a==b else 'Full holds' if a==j['Internal'] else 'Mismatch holds' if b==j['Internal'] else 'both switch'),
   net=int(w.sum()),half=[int(h.sum()) for h in np.split(w,2)],correct=int((w==1).sum()),harm=int((w==-1).sum()),gain=e.mean(),align=align,move=move,
   gap=24*(u[a]-u[b]),other=24*(v[b]-v[a]),pair=np.mean((v[a]-v[b]-w)**2-(u[a]-u[b]-w)**2))
 rows.append(x)
def take(s):
 scores={k:sum(x['scores'][k] for x in s) for k in s[0]['scores']}
 o=dict(n=len(s),scores=scores)
 if 'Mismatch' in scores:
  val=np.array([x['net'] for x in s])
  o.update(net=val.sum(),wtl=[sum(val>0),sum(val==0),sum(val<0)],halves=np.sum([x['half'] for x in s],axis=0),
   **{k:sum(x[k] for x in s) for k in ('correct','harm','gap','other')},
   **{k:np.mean([x[k] for x in s]) for k in ('align','move','gain','pair')})
 return o
matched=[x for x in rows if 'sw' in x];none=[x for x in rows if 'sw' not in x];changed=[x for x in matched if x['sw']]
R=dict(matched=take(matched),unmatched=take(none),changed=take(changed),strata={})
for k in ['entry','receipt','active','law','relation','inner']:
 R['strata'][k]={str(v):take([x for x in changed if x[k]==v]) for v in sorted({x[k] for x in changed})}
assert R['matched']['net']==-12 and np.isclose(R['matched']['gain'],T['transfer']['Mismatch']['relative']['mean'])
a=raw('T.plan')
delta=np.array([sum(b['loss'] for b in s['blocks'])-sum(b['loss'] for b in r['blocks']) for r,s in a])
R['flowWTL']=[sum(delta>0),sum(delta==0),sum(delta<0)]
R['witnesses']=[(x['root'],x['r']['bit'],x['r']['hit'],x['r']['F']-x['r']['A']) for x in T['coverage']['end2end']['details'] if x['r']['hit']]
R['rows']=rows
save("diagnosis.json",R)
