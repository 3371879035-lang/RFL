"""Pure numerical cross-fold and summary checks: no simulator/controller."""
from audit529 import *
from verifyPost import winner
from verifyA import compare,verify_episode

def inspect_summary(p,g):
 weights={'internal':[],'external':[]};changed=internal=0;diff=[];win=np.zeros(2,int)
 for row,rec in zip(p,g,strict=True):
  a=row['review'];dm,dx=a['dm'],a['dx']
  assert not dm[:,42:234].any() and not dx[:,83:].any()
  for i,h in enumerate([row['H'],row['receipt']['Full']]):
   assert np.allclose(dm[i,38:42],[h['bit']&1,h['bit']>>1,len(h['hits'])/14,len(h['state'])/14])
  for k in weights:
   z=a[k][row['f']].astype(float)
   weights[k].append(float(np.mean(1/(1+np.exp(z[:,0]-z[:,1])))))
  S=rec['scores'];aa=S['SummaryPre'];b=S['Summary']
  changed+=int(aa['j']!=b['j']);internal+=int(S['Internal']['j']!=S['Pre']['j'])
  diff.append((b['top']-aa['top'])/24);win+=[aa['top'],b['top']]
 return dict(relative=ci([r['scores']['SummaryPre']['relative']-r['scores']['Summary']['relative'] for r in g]),changed=changed,internal_changed=internal,gain=ci(diff),wins=win,**{k:ci(v) for k,v in weights.items()})

def check_summary(m):
 chain('summary')
 p=raw('summary.plan');y=raw('summary.grade')
 assert [h['r'] for h in p]==m['sumcheck']
 return inspect_summary(p,[compare(h,v) for h,v in zip(p,y,strict=True)])

if __name__=='__main__':
 m=read('roots.json')
 result=check_summary(m);print(result);save('summary.audit',result)
