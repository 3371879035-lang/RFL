"""Read only predictions and grades after sealed C scoring. Descriptive, no policy or simulator."""
from audit529 import *
from power529 import endpoints
z=dict(C=read('gateC.json')['report'])
aux=endpoints(z['C'])[1]
seal=chain('C')
s=z['C']['stream']
records=raw('stream.plan');scores=raw('stream.grade')
def part(ix,condition):
 out=[]
 for i in ix:
  group=records[i];y,_,laws=scores[i]
  a,b=group[0]['blocks'],group[3]['blocks']
  use=[j for j in range(8) if condition(j,laws)]
  loss=sum(b[j]['loss']-a[j]['loss'] for j in use)
  win=int((y[0,use]==3).sum()-(y[3,use]==3).sum())
  diffs=sum(a[j]['plan']!=b[j]['plan'] for j in use)
  out.append([loss,win,len(use),diffs])
 m=np.array(out)
 return dict(n=len(ix),blocks=m[:,2].sum(),changed=m[:,3].sum(),failure=m[:,0].sum(),win=m[:,1].sum(),loss_ci=ci(m[:,0]),win_ci=ci(m[:,1]),wtl=[(np.sign(m[:,0])==k).sum() for k in [1,0,-1]])
def byrate(ids):
 return {k:part(ids,fn) for k,fn in [('all',lambda j,x:True),('initial',lambda j,x:j==0),('changed',lambda j,x:j and x[j]!=x[j-1]),('same',lambda j,x:j and x[j]==x[j-1])]}
d={name:byrate(ids) for name,ids in [('all',range(len(records))),('225',range(0,len(records),2)),('400',range(1,len(records),2))]}
for key,val in d.items():
 for k,m in val.items():print(key,k,*[m[i] for i in ['blocks','failure','win','changed']],round(m['loss_ci']['lo'],4),round(m['loss_ci']['hi'],4))
assert d['all']['all']['failure']==s['arms']['reset']['failure']-s['arms']['rfl']['failure']
del records,scores
save('boundary.json',dict(exploratory=aux,reset=d,hashes=seal))
