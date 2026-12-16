"""Post-stop matched outcome transitions. Descriptive only."""
from stats528 import *
assert read('RESULTS.json')['status']=='STOP_PILOT'
p=raw('stream.plan');g=raw('stream.grade')
A=np.zeros((3,512,3,4,4),int)
for n,(grp,(y,laws)) in enumerate(zip(p,g)):
 seen=set()
 for j,b in enumerate(grp[0]['blocks']):
  a=b['log'][0][1]['bit']
  if a in seen and a!=3:
   for k in range(3):
    np.add.at(A[k,n,a],(y[0,j],y[1+k,j]),1)
  seen.add(a)
out={}
for k,x in zip(['10','01','11'],A):
 new=[];old=[]
 for a in range(3):
  self_=x[:,a,a,a]
  new.append(x[:,a,:,a].sum(1)-self_)
  old.append(x[:,a,a,:].sum(1)-self_)
 u,v=np.sum(new,0),np.sum(old,0);delta=u-v
 assert delta.sum()==read('RESULTS.json')['stream'][k]['rec']-read('RESULTS.json')['stream']['00']['rec']
 out[k]=dict(added=u.sum(),spared=v.sum(),added_code=np.sum(new,1),spared_code=np.sum(old,1),matrix=x.sum(0),less_same_more=[np.sum(np.sign(delta)==i) for i in [-1,0,1]],range=[delta.min(),delta.max()])
 print(k,u.sum(),v.sum(),out[k]['less_same_more'],x.sum(0))
save('moves.json',out)