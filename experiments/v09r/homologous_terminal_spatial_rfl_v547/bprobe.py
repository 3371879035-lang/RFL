from quick import *
from collections import defaultdict
def audit(h):
 g=defaultdict(list);event=defaultdict(list)
 for z,y,p,r,Q in h:
  q=y.sum(1)-y[0].sum();v,a,heads=E.project(p,z,rd('bfit.json'),True)
  a=np.r_[0,a];u=valueof(p,'r')
  for k,s in dict(raw=u,xor=v,anchor=a,isolated=v-a/len(q),direct=p[:,0]-p[0,0],common=(u+v)/2).items():
   j=1+s[1:].argmax()
   op='back' if j==1 else 'keep' if Q[0][:4]==Q[j][:4] else 'new'
   g[k].append([r%2,q[j],(s[j]>0)*q[j],s[j]*24,(y[j]>y[0]).sum(),(y[j]<y[0]).sum()])
   event[(k,op)].append(g[k][-1])
  j=1+u[1:].argmax();l=1+v[1:].argmax()
  if j!=l:
   op=lambda j:0 if j==1 else 1 if Q[0][:4]==Q[j][:4] else 2
   event[(op(j),op(l))].append([r%2,q[j],q[l],q[l]-q[j],(y[l]>y[j]).sum(),(y[l]<y[j]).sum()])
 for k,rr in list(g.items())+list(event.items()):
  if k[0] in ['anchor','isolated','direct','common']:continue
  x=np.array(rr)
  print(k,len(rr),x.sum(0).round(2),'held',x[x[:,0]==0].sum(0)[1:3])
  if k in ['xor','raw']:print('Q4',x[x[:,3].argsort()][-len(rr)//4:].sum(0).round(1))
if __name__=='__main__':
 print('train',len(pickle.loads(Path('bt.pkl').read_bytes())),rd('bfit.json')['events'])
 audit(pickle.loads(Path('bv.pkl').read_bytes()))