"""Post-stop analysis of sealed data; no imports from simulator or policies."""
from audit519 import *
from collections import Counter
def describe(rows):
 if not rows:return {'n':0}
 gap=np.array([r['diff'] for r in rows])
 return dict(n=len(rows),wtl=[(gap>0).sum(),(gap==0).sum(),(gap<0).sum()],ci=ci(gap/24) if len(rows)>1 else None,**{k:np.sum([r[k] for r in rows],0) for k in ['counts','diff','rescue','harm','halves','predicted','pair']})
def transfer():
 cases=[]
 for row,g in zip(raw('T.transfer'),raw('T.grade'),strict=True):
  if 'Mismatch' not in row['pred']:continue
  names=['Pre','Full','Mismatch','Summary','StrongFull','Repeat','Internal']
  f=row['f']; y=g[0][:,f,2].astype(int)
  pr=np.array([row['pred'][k][f,2] for k in names])
  idx=pr.argmax(1);i,j,l=idx[:3]
  diff=y[:,j]-y[:,l]
  pred=pr[:,j]-pr[:,l]
  pp=pred[1:3];pair=np.mean((pp[1]-diff)**2-(pp[0]-diff)**2)
  cases.append(dict(root=row['r'],counts=y[:,idx].sum(0),picks=idx,diff=diff.sum(),halves=diff.reshape(2,12).sum(1),
   predicted=pp*24,pair=pair,rescue=(diff>0).sum(),harm=(diff<0).sum(),entry=row['H']['bit'],practice=row['receipt']['Full']['bit'],
   switched='both' if j!=i and l!=i else 'Full' if j!=i else 'Mismatch' if l!=i else 'neither'))
 contested=[x for x in cases if x['picks'][1]!=x['picks'][2]]
 groups=dict(all=describe(cases),contest=describe(contested))
 for mode in ('Full','Mismatch','both'):
  groups[mode]=describe([x for x in contested if x['switched']==mode])
 for k in ['practice','entry']:
  for b in range(4):groups[k+str(b)]=describe([x for x in contested if x[k]==b])
 for k,x in groups.items():
  if x['n']:print(k,x['n'],x['counts'],x['diff'],x['wtl'],x['rescue'],x['harm'],x['halves'],x['predicted'])
 return dict(names=names,records=cases,groups=groups)
def chains():
 c=read('RESULTS.json')['T']['coverage']
 data=[]
 for h,b in zip(raw('T.cover'),raw('T.endgrade'),strict=True):
  if not b:continue
  r,d,s=[h['chains'][a] for a in 'rds']
  ar,ad=r['a'],d['a'];fr,fd=r['final'],d['final']
  actions=[ar,ad,s['a']]
  broad=[a[0][2:4]==(-100,100) for a in actions]
  family=[(a[0][0],a[0][-1]) for a in actions]
  flag=int(r['v']['executed']!=d['v']['executed'])+2*int(any(y[ar]['executed']!=y[ad]['executed'] for _,y in b))
  yy=np.array([[y[q]['bit']==3 for q in (ar,ad,fr,fd)] for _,y in b],int)
  a=yy.sum(0)
  data.append(dict(root=h['r'],program=actions,group=flag,family=family,broad=broad,net=[a[0]-a[1],a[2]-a[3]]))
 def summary(d):
  return dict(n=len(d),net=np.sum([x['net'] for x in d],0))
 reports=dict(all=summary(data),broad=np.sum([x['broad'] for x in data],0),rd_32=summary([x for x in data if x['family'][:2]==[(3,2),(3,2)] and x['broad'][:2]==[False,True]]))
 for flag in range(4):reports[str(flag)]=summary([x for x in data if x['group']==flag])
 for i,k in enumerate('rds'):
  reports[k]=Counter(str(x['program'][i]) for x in data).most_common(6)
 print(reports)
 print('raw',sum(round((r['obs'][0]-r['obs'][1])*32) for r in c['post']['rows'] if r['p'][0]>r['p'][1]))
 return dict(summary=reports,details=data)
if __name__=='__main__':
 assert read('RESULTS.json')['decision']=='STOP_T'
 save('diagnosis.json',dict(exploratory=True,transfer=transfer(),chain=chains()))
