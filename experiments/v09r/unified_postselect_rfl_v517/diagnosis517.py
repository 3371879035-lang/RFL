"""Post-stop descriptive decomposition, archived T and held-out G only."""
from audit517 import *
from verifyRevision import evidence
from collections import defaultdict
def analyze(tag):
 g=tag=='G'
 p=raw('G.plan' if g else 'T.transfer')
 t=raw(tag+'.grade')
 records=[];buckets=defaultdict(list)
 for h,b in zip(p,t,strict=True):
  d=evidence(h,h['r']%4 if g else None)
  if 'Mismatch' not in d:continue
  i,j,r,a,_=d['Full'];ip,k,m,c,_=d['Mismatch'];assert i==ip
  ys=b[0][:,h['f'],2].astype(int)
  y=ys.sum(0)
  z=(ys[:,a]-ys[:,c])
  rec=dict(root=h['r'],pre=i,raw=[j,k],final=[a,c],prices=[r,m],totals=y[[i,j,k,a,c]],
      rawgap=y[j]-y[k],finalgap=y[a]-y[c],fullcost=y[a]-y[j],mmcost=y[c]-y[k],rescue=(z>0).sum(),harm=(z<0).sum(),halves=z.reshape(2,12).sum(1))
  assert rec['finalgap']==rec['rawgap']+rec['fullcost']-rec['mmcost']
  records.append(rec)
  buckets['all'].append(rec)
  buckets['rawdiff%d_finaldiff%d'%(j!=k,a!=c)].append(rec)
  if a!=c:buckets['switchFull%d_Mismatch%d'%(a!=i,c!=i)].append(rec)
  buckets['vetoFull%d_Mismatch%d'%(a!=j,c!=k)].append(rec)
 def stats(group):
  s=np.array([x['finalgap'] for x in group])
  return dict(n=len(group),wtl=[int((s>0).sum()),int((s==0).sum()),int((s<0).sum())],
      **{key:np.sum([x[key] for x in group],axis=0) for key in ['totals','rawgap','finalgap','fullcost','mmcost','rescue','harm','halves']})
 return dict(groups={k:stats(v) for k,v in buckets.items()},contests=[r for r in records if r['rawgap'] or r['finalgap'] or r['raw'][0]!=r['raw'][1] or r['final'][0]!=r['final'][1]])
if __name__=='__main__':
 assert read('RESULTS.json')['decision']=='STOP_T'
 ans={k:analyze(k) for k in ['G','T']}
 for tag,z in ans.items():
  print(tag)
  for key,x in z['groups'].items():
   print(key,x['n'],x['totals'],x['rawgap'],x['finalgap'],x['rescue'],x['harm'],x['halves'],x['wtl'])
 save('diagnosis.json',ans)
