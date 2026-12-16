"""Post-stop descriptive analysis, no model imports or new simulator draws."""
from audit509 import *
from verifyA import compare
def dist(x):
 x=np.asarray(x)
 return dict(n=len(x),net=x.sum(),win=(x>0).sum(),tie=(x==0).sum(),loss=(x<0).sum(),ci=ci(x) if len(x)>1 else None)
pairs=[(a,compare(a,b)['scores']) for a,b in zip(raw('T.transfer'),raw('T.grade'),strict=True)]
report={}
for key in ['Pre','Summary','Mismatch','StrongFull','Internal']:
 sub=[(a,b) for a,b in pairs if key in b]
 dif=[x['Full']['top']-x[key]['top'] for _,x in sub]
 report[key]=dict(changed=sum(x['Full']['j']!=x[key]['j'] for _,x in sub),outcome=dist(dif),toprate=ci(np.array(dif)/24))
 if key=='Mismatch':
  report['flips']=[(a['r'],x['Full']['top'],x[key]['top']) for a,x in sub if x['Full']['j']!=x[key]['j']]
diff=np.concatenate([a['pred']['Summary'][a['f'],2]-a['pred']['Pre'][a['f'],2] for a,b in pairs])
report['IndependentSummaryMinusRFLPre']=dict(changed=sum(x['Pre']['j']!=x['Summary']['j'] for _,x in pairs),maxabs=np.abs(diff).max(),meanabs=np.abs(diff).mean())
c=read('RESULTS.json')['T']['coverage']['details']
report['external']=dict(full_minus_shared=dist([x['wins'][1]-x['accessibleY'] for x in c]),shared_minus_independent=dist([x['accessibleY']-x['ordinaryY'] for x in c]),full_minus_independent=dist([x['wins'][1]-x['ordinaryY'] for x in c]))
for v in ['summary','ordinary','accessible']:
 y={'summary':'swins','ordinary':'ordinaryY','accessible':'accessibleY'}[v]
 report['local_'+v]=dist([x['wins'][1]-x[y] for x in c])
report['wins_by_band']=dict(witness=dist([x['wins'][1]-x['AO'][0] for x in c if x['pick']]),other=dist([x['wins'][1]-x['AO'][0] for x in c if not x['pick']]))
save('postmortem.json',report)
print({k:v for k,v in report.items() if k!='flips'})
