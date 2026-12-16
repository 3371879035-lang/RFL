import quick as T
from quick import *
from scipy.optimize import nnls
def init2(path=None):
 T.init('afit.json')
 if path:T.model['go']=rd(path)
def menu(h,b):
 local=[u for u in h if u[2]==b]
 C=proposals(local)[0];past={}
 for q,v,t,*_ in h:
  if t!=b and q not in C:past.setdefault(q,[]).append(v['y'][2])
 score=lambda q:(1+sum(past[q]))/(2+len(past[q]))
 if past:
  best=max(past,key=score)
  if score(best)>.5 or len(C)<K:C=C[:K-1]+[best]
 return C
def compare(h,Q,b,n):
 m,o,s,_,=base(h,Q,b,'go',n)
 # same scores, compact contrast (not replicated across states)
 _,_,u,*_=U.comparison(T.w,'r',h,Q,b,False,n)
 x=np.r_[np.eye(3)[s],u[[1,3,4,5,11,13,14,15,16]],u[7]-u[8],u[9]-u[10],u[18]-u[19],u[20]-u[21],u[24]-u[25],u[26]-u[27],u[29:32]-u[32:35]]
 return m,o,s,x
def episode2(c,t,q,h,b,mode,n=1024,collect=None):
 left=n;log=[]
 while left:
  v=play(c,t+len(log),q,left);left-=v['n']
  if v['y']==None:break
  log.append(v['y'][2]);h=(h+[packet(q,v,b)])[-L:]
  if left:
   Q=menu(h,b)
   if h[0][2]==b or len(Q)==1:q=plain(T.w,'r',h,Q,b,False);continue
   m,o,s,x=compare(h,Q,b,left)
   use=mode=='always' or mode=='adaptive' and x@T.model['go']['w']>0
   if collect!=None:collect.append((h,Q,m,o,s,x,left))
   q=Q[m if use else o]
 return h,pick(h,b,'end',0,mode),sum(1-l for l in log),int(len(log)>0 and not log[0])
def sample2(i):
 r=root(P,12,i,True);c,H,q=warm(r);c=W.context(r,0,i%2);cases=[]
 episode2(c,10000,q,H,1,'local',collect=cases)
 out=[]
 for h,Q,m,o,s,x,n in cases:
  def lab(j):
   vals=[]
   for k in range(3):
    _,f,nc,first=episode2(c,20000+1000*k,Q[j],h,1,'local',n)
    vals.append([-first,-nc*256/n,sum(confirm(c,f,40000+k*10,4))/4])
   return np.mean(vals,axis=0)
  y=lab(m)-lab(o) if m!=o else np.zeros(3)
  out.append((s,m!=o,x,y))
 return out
def fit2(rows):
 data=[]
 for i,row in enumerate(rows):
  d=sum(v[1] for v in row)
  for s,active,x,y in row:
   if active:data.append((i,s,1/d,x,y))
 idx,s,w,x,y=map(np.array,zip(*data));g=y[:,1]
 def fit(t):
  xx=x[t]*w[t,None]
  return np.linalg.solve(xx.T@x[t]+4*np.eye(x.shape[1]),xx.T@g[t])
 folds=idx//2%4;h=idx//16%5==4
 p=g*0
 for k in range(5):
  t=(folds==k)&~h if k<4 else h
  p[t]=x[t]@fit(~t&~h)
 return dict(w=fit(idx>=0).tolist(),summary=[dict(n=len(np.unique(idx[t])),states=np.bincount(s[t],minlength=3).tolist(),M=(y[t]*w[t,None]).sum(0).tolist(),adaptive=(y[t]*w[t,None]*(p[t]>0)[:,None]).sum(0).tolist()) for t in (~h,h)])
def ae2(i):
 T.episode=episode2
 return T.agroup((i,22))
def be2(i):
 return bdata((i+10**9*2,False))
def blend(tr):
 x=[];y=[]
 for k in range(4):
  fit=fitB([q for q in tr if (q[3]//2)%4!=k])
  for z,t,p,r,Q in tr:
   if (r//2)%4!=k:continue
   u=E.project(p,z,fit)
   x.extend(np.c_[u,p[:,0]-p[0,0]][1:]/np.sqrt(len(Q)-1))
   y.extend((t[1:]-t[0]).mean(1)/np.sqrt(len(Q)-1))
 return nnls(np.array(x),y)[0]
if __name__=='__main__':
 check()
 put('REPAIR_LOCK.json',{k:digest(k) for k in ['REPAIR.md','repair.py','afit.json','bfit.json','bt.pkl','QUICK_LOCK.json','A.json','B.json','isolation.json']})
 tr=pickle.loads(Path('bt.pkl').read_bytes());b=rd('bfit.json')
 u,v=blend(tr);put('blend.json',[u,v]);stamp('blend',u,v)
 with Pool(11,initializer=init2) as p:
  ev=gather(p,'bv2',be2,range(768))
  save('B2',beval(ev,lambda z,p,Q:u*E.project(p,z,b)+v*(p[:,0]-p[0,0])))
  ar=gather(p,'at2',sample2,range(2048));put('go2.json',fit2(ar))
 with Pool(11,initializer=init2,initargs=('go2.json',)) as p:
  ev=gather(p,'av2',ae2,range(512))
  save('A2',aeval(ev))
