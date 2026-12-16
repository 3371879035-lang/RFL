"""After STOP_T only; read archived forecasts and rewards; no training or new tapes."""
from audit509 import *
from verifyA import compare
def stat(z,scale=24):
 d=np.asarray(z)
 return dict(n=len(d),sum=d.sum(),plus=(d>0).sum(),minus=(d<0).sum(),delta=ci(d/scale) if len(d)>1 else None)
out={}
for tag in ('summary','T'):
 rows=raw('summary.plan' if tag=='summary' else 'T.transfer')
 data=[compare(a,b)['scores'] for a,b in zip(rows,raw(tag+'.grade'),strict=True)]
 test={}
 for aa,bb in [('Summary','SummaryPre'),('SummaryPre','Pre'),('Internal','Pre'),('Full','Summary'),('Full','Internal')]:
  x,y=aa,bb
  diff=np.array([g[x]['top']-g[y]['top'] for g in data]);chg=np.array([g[x]['j']!=g[y]['j'] for g in data])
  test[aa+'-'+bb]=dict(relative=ci([g[bb]['relative']-g[aa]['relative'] for g in data]),all=stat(diff),changed=stat(diff[chg]))
 test['summary_motion']=dict()
 for f,b in [('external','Summary'),('internal','Internal')]:
  weights=[]
  for row in rows:
   a=row['review'][f][row['f']].astype(float);weights.extend(1/(1+np.exp(a[:,0]-a[:,1])))
  test['summary_motion'][f]=dict(quantiles=np.quantile(weights,[0,.05,.5,.95,1]),n=len(weights))
 out[tag]=test
p=raw('cross.plan');y=raw('cross.grade');oof=raw('cross.oof')
pairs=[(h,b) for (_,h),b in zip(p,y,strict=True) if h]
gains={}
for name,d in oof.items():
 vals=[]
 for i,(h,b) in enumerate(pairs):
  k=name[:-1];a=h['cells'][k][name[-1]]
  yy=b[k][0]
  vals.append(int((yy[:,a['j']]==3).sum()-(yy[:,0]==3).sum()) if d[i]>0 else 0)
 gains[name]=np.array(vals)
out['paired_oof']={k+j:stat(gains[k+'cover'+j]-gains[k+'top'+j],32) for k in 'rs' for j in 'rs'}
out['flow']=stat([sum(b['loss'] for b in s['blocks'])-sum(b['loss'] for b in r['blocks']) for r,s in raw('T.plan')],1)
save('evidence.json',out)
for k in ('summary','T'):print(k,out[k]['Summary-SummaryPre'],out[k]['Full-Summary'],out[k]['summary_motion'])
print(out['paired_oof'])
