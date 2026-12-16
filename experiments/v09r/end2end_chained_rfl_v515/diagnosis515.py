"""After STOP_A. Read only previously submitted predictions and outcomes."""
from audit515 import *
from scipy.stats import ttest_1samp
result=read("RESULTS.json")
assert result['decision']=='STOP_A'
def summarize(x):
 v=np.array([z['delta'] for z in x])
 return dict(n=len(x),CI=ci(v) if len(x)>1 else None,sim=ci(v,3) if len(x)>1 else None,
  t=float(ttest_1samp(v,0).statistic) if len(x)>1 and v.std()>0 else None,
  p=float(ttest_1samp(v,0).pvalue) if len(x)>1 and v.std()>0 else None,
  net=sum(z['win'] for z in x),switch=sum(z['switch'] for z in x),rescue=sum(z['rescue'] for z in x),
  harm=sum(z['harm'] for z in x),align=np.mean([z['align'] for z in x]),move=np.mean([z['move'] for z in x]),
  pair=ci([z['pair'] for z in x if z['switch']]) if sum(z['switch'] for z in x)>1 else None)
def calc(tag):
 chain(tag)
 cases=raw(tag+('.transfer' if tag=='T' else '.plan'))
 scores=raw(tag+'.grade');out={}
 for k in ['Mismatch','Summary','Pre','StrongFull']:
  rows=[]
  for m,(y,_) in zip(cases,scores,strict=True):
   if k not in m['pred']:continue
   p=m['pred'];ids=m['f'];a=p['Full'][ids,2];b=p[k][ids,2];y=y[:,ids,2].astype(float)
   i=a.argmax();j=b.argmax()
   d=center(a-b);align=2*np.mean(d*center(y-b));move=np.mean(d**2)
   delta=np.mean(center(y-b)**2)-np.mean(center(y-a)**2)
   assert np.isclose(align-move,delta)
   gain=y[:,i]-y[:,j];err=(b[i]-b[j]-gain)**2-(a[i]-a[j]-gain)**2
   rows.append(dict(r=m['r'],pair=err.mean(),switch=bool(i!=j),law=m['z'],donor=m['attempts'].get(k,[None,None])[1],
     delta=delta,align=align,move=move,win=int(gain.sum()),rescue=int((gain==1).sum()),harm=int((gain==-1).sum()),receipt=m['receipt']['Full']['bit']))
  base=summarize(rows)
  ref=result[tag]['effects' if tag=='A' else 'transfer'][k]['relative']
  assert abs(base['CI']['mean']-ref['mean'])<1e-12
  out[k]=dict(total=base,by={})
  for key in ['switch','receipt','law','donor']:
   out[k]['by'][key]={str(v):summarize([x for x in rows if x[key]==v]) for v in sorted(set(z[key] for z in rows))}
  out[k]['rows']=rows
 return out
data={t:calc(t) for t in ('T','A')}
flow=raw('T.plan')
g=np.array([sum(b['loss'] for b in s['blocks'])-sum(b['loss'] for b in r['blocks']) for r,s in flow])
data['flowWTL']=[sum(g>0),sum(g==0),sum(g<0)]
e=result['T']['coverage']['end2end']
data['witnesses']=[(x['root'],x['r']['hit'],x['r']['F']-x['r']['A']) for x in e['details'] if x['r']['hit']]
save('diagnosis.json',data)
for t in ('T','A'):
 print(t,data[t]['Mismatch']['total'])
 for key in ['law','switch','receipt']:
  print(key,[(u,v['n'],round(v['CI']['mean'],7),v['net']) for u,v in data[t]['Mismatch']['by'][key].items() if v['CI']])
print('A Summary',data['A']['Summary']['total'])
print(data['flowWTL'],data['witnesses'])
print(result['T']['flow']['low']['effect'],result['T']['flow']['high']['effect'])
