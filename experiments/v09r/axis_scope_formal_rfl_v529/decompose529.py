"""Post-stop secondary checks on immutable logs. All errors measured on common scored tapes."""
from audit529 import *
assert read('RESULTS.json')['decision']=='STOP_B'
def analyze(g,d,arm,base):
 Z=[];tot=np.zeros((4,4,4),int);loss=[]
 for group,y in zip(g,d,strict=True):
  seen=set();counts=np.zeros((4,4,4),int);fail=[]
  for j,b in enumerate(group[arm]['blocks']):
   e=b['log'][0][1]['bit'];assert group[base]['blocks'][j]['log'][0]==b['log'][0]
   index=e if e!=3 and e in seen else 3
   seen.add(e)
   np.add.at(counts[index],(y[base,j],y[arm,j]),1)
   fail.append(group[base]['blocks'][j]['loss']-b['loss'])
  tot+=counts;loss.append(fail);Z.append(counts.sum(1)-counts.sum(2))
 Z=np.array(Z);loss=np.array(loss)
 def effect(v):
  return dict(net=v.sum(),ci=ci(v),wtl=[(np.sign(v)==k).sum() for k in [1,0,-1]])
 def axes(m):
  return dict(late=effect(m[:,0]+m[:,2]),damage=effect(m[:,0]+m[:,1]),dual=effect(m[:,3]),codes=m.sum(0))
 return dict(matrix=tot,rec=effect(np.trace(Z[:,:3,:3],axis1=1,axis2=2)),by_entry=[axes(Z[:,i]) for i in range(4)],repeated=axes(Z[:,:3].sum(1)),all=axes(Z.sum(1)),fewer_failure=effect(loss.sum(1)),by_block=loss.sum(0))
chain('B')
r=analyze(raw('B.plan'),[x[0] for x in raw('B.grade')],0,1)
assert r['rec']['net']==678
m=raw('mem/stream.plan');g=[x[0] for x in raw('mem/stream.grade')]
a=analyze(m,g,2,0);u=analyze(m,g,1,0)
assert a['rec']['net']==81 and u['rec']['net']==-41
save('axes.json',dict(B=r,axis=a,unified=u))
for s in [r,a,u]:
 print(s['by_block'],s['fewer_failure']['wtl'])
 for x in [*s['by_entry'],s['repeated'],s['all']]:
  print(x['codes'],*[str(y)+' '+str(x[y]['net'])+' '+str([round(x[y]['ci'][k],4) for k in ['lo','hi']]) for y in ('late','damage')])
