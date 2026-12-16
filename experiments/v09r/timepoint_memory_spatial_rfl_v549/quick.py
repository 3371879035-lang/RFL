from train546 import *
import use546 as U,exclusive as E,stage546 as S
from check import old,check
from audit546 import ci,loss
import pickle
P=22210000000000000
def init(path=None):
 global w,model
 S.init(old(546)/'dev');w=S.models['r']
 model=rd(path) if path else None
def base(h,Q,b,task,left):
 m,o,z,mi,oi,p=U.comparison(w,'r',h,Q,b,task!='go',left if task=='go' else 0)
 # count experiences before the present trial. disjoint state by previous cross-block trials
 state=int(z[-3]>0)+int(z[-2]>0)
 z=z if task=='go' else np.delete(z,1)
 features=np.r_[z,np.outer(np.eye(3)[state],z).ravel()]
 return m,o,state,features
def pick(h,b,task,left,mode):
 Q=proposals(h)[0]
 if len(Q)==1:return Q[0]
 if h[0][2]==b:return plain(w,'r',h,Q,b,task!='go')
 m,o,s,z=base(h,Q,b,task,left)
 if mode=='always':return Q[m]
 if mode=='local' or m==o:return Q[o]
 return Q[m if z@model[task]['w']>0 else o]
def episode(c,t,q,h,b,mode,n=BUDGET,take=None):
 log=[];left=n
 while left:
  v=play(c,t+len(log),q,left);left-=v['n'];log.append(v['y'])
  if v['y']==None:break
  h=(h+[packet(q,v,b)])[-L:]
  if left:
   if take!=None and left>=256:take.append((h,left))
   q=pick(h,b,'go',left,mode)
 return h,pick(h,b,'end',0,mode),sum(x!=None and not x[2] for x in log),int(log[0][2]) if log[0] else 0
def warm(r):
 c=W.context(r)
 M,q,_,_=block(c,0,W.incumbent(c),[],0,'r',w)
 return c,M,q
def confirm(c,q,t,n=16):
 return [W.roll(c,t+j,q)['y'][2] for j in range(n)]
def atrain(i):
 r=root(P,10,i,True);c,M,q=warm(r);c=W.context(r,0,i%2)
 h=(M+[packet(q,play(c,10000,q),1)])[-L:]
 take=[]
 end=episode(c,10000,q,M,1,'local',take=take)[0]
 mid,left=take[(i//2)%len(take)]
 out={}
 for k,H,n in [('one',h,0),('end',end,0),('go',mid,left)]:
  Q=proposals(H)[0]
  if len(Q)==1:Q=Q*2
  m,o,s,z=base(H,Q,1,k,n)
  def payoff(j):
   if k!='go':return np.array([sum(confirm(c,Q[j],30000 if k=='one' else 31000))/16])
   _,f,nc,first=episode(c,40000,Q[j],H,1,'local',n)
   return np.array([first,-nc*256/n,sum(confirm(c,f,50000))/16])
  y=payoff(m)-payoff(o) if m!=o else np.zeros(3 if k=='go' else 1)
  out[k]=(s,int(m!=o),z,y)
 return out
def bdata(job):
 i,tr=job;r=root(P,11 if tr else 21,i,tr);c=W.context(r)
 o=W.incumbent(c);h=[packet(o,play(c,0,o),0)]
 Q=proposals(h)[0]
 if len(Q)<2 or h[0][1]['y'][2]:return
 x,l=inputs(h,Q,'r',0)
 u=np.mean([net(z,x,l)[:,3] for z in w[0]],axis=0)
 a=Q[1+int(u[1:].argmax())]
 h.append(packet(a,play(c,1,a),0))
 if not state(h)[1]:return
 Q=proposals(h)[0];p=predict(w[0],'r',h,Q,0)
 z=E.descriptor(p,*inputs(h,Q,'r',0))
 y=np.array([confirm(c,q,50000,24) for q in Q])
 assert Q[0]==a and np.isin(y,[0,1]).all()
 return z,y,p,r,Q
def fitA(rows):
 out={}
 for k in ['one','end','go']:
  s,d,x,y=map(np.array,zip(*(r[k] for r in rows)))
  y=y.mean(1);idx=np.arange(len(y));held=idx//16%5==4;f=idx//2%4
  def fit(mask):
   a=x[mask];return np.linalg.solve(a.T@a+np.eye(x.shape[1])*4,a.T@y[mask])
  active=d>0;v=y*0
  for i in range(5):
   test=held if i==4 else (~held)&(f==i)
   v[test]=x[test]@fit(active&~held&~test)
  out[k]=dict(w=fit(active).tolist(),summary=[dict(total=int(m.sum()),states=np.bincount(s[m],minlength=3).tolist(),M=float(y[m].sum()),adaptive=float(y[m&(v>0)].sum())) for m in (active&~held,active&held)])
 return out
def fitB(rows):
 return E.fit(rows,0)
def agroup(job):
 i,group=job;r=root(P,group,i);c,M,q=warm(r);dst=W.context(r,0,1)
 strict=all(sum(confirm(c,q,t,8))>=4 and sum(confirm(dst,q,t,8))<=2 for t in (1000000,1000100))
 before=sum(confirm(dst,q,1000200))
 h=(M+[packet(q,play(dst,60000,q),1)])[-L:];Q=proposals(h)[0]
 a=dict(r=r,strict=strict,before=before)
 if len(Q)>1:
  m,o,s,z=base(h,Q,1,'one',0)
  a.update(m=m,o=o,s=s,z=z.tolist())
 for mode in ('clear','local','always','adaptive'):
  hist=M;caps=[]
  for b in range(1,6):
   hist,f,n,_=episode(c,b*10000,q,[] if mode=='clear' else hist,b,mode)
   caps.append(n)
  a[mode]=dict(caps=caps)
  if mode!='clear':
   act=pick(h,1,'one',0,mode)
   a[mode].update(gain=sum(confirm(dst,act,1000200))-before,idx=Q.index(act))
 return a
def aeval(rows):
 res={}
 for name,sub in [('all',rows),('seen',rows[1::2]),('held',rows[::2])]:
  L=np.array([[sum(a[k]['caps']) for k in ['clear','local','always','adaptive']] for a in sub])
  G=np.array([[a[k]['gain'] for k in ['local','always','adaptive']] for a in sub if a['strict']])
  res[name]=dict(n=len(sub),strict=len(G),saved=(L[:,0:1]-L[:,1:]).sum(0).tolist(),gain=G.sum(0).tolist(),vs=[(ci(L[:,j+1]-L[:,3]),ci(G[:,2]-G[:,j])) for j in (0,1)])
 res['pass']=all(g[-1]>max(0,*g[:-1]) for g in [res['all'][k] for k in ['saved','gain']])
 return res
def beval(rows,func):
 vals=[]
 for z,y,p,r,Q in rows:
  raw=valueof(p,'r');alt=func(z,p,Q)
  a=y.sum(1);out=[r]
  for v in (raw,alt):
   j=int(1+v[1:].argmax());out.extend([a[j]-a[0],(a[j]-a[0])*(v[j]>0),v[j]*y.shape[1],j])
  vals.append(out)
 res={}
 for name,idx in [('all',vals),('seen',[v for v in vals if v[0]%2]),('held',[v for v in vals if not v[0]%2])]:
  g=np.array(idx);q=g[g[:,7].argsort()][-int(len(g)/4):]
  res[name]=dict(n=len(g),raw=g[:,1:4].sum(0).tolist(),alt=g[:,5:8].sum(0).tolist(),Q4=q[:,5:8].sum(0).tolist(),vs=[ci(g[:,i+4]-g[:,i]) for i in (1,2)])
 res['pass']=all(a>max(0,r) for r,a in zip(res['all']['raw'][:2],res['all']['alt'][:2]))
 return res
def gather(pool,name,fun,jobs):
 rows=[]
 for i,v in enumerate(pool.map(fun,jobs,chunksize=4)):
  if v!=None:rows.append(v)
  if (i+1)%512==0:stamp(name,i+1)
 with open(name+'.pkl','xb') as f:pickle.dump(rows,f)
 return rows
def save(name,res):
 put(name+'.json',res);stamp(name,res['pass'],res['all'])
if __name__=='__main__':
 check();put('QUICK_LOCK.json',{k:digest(k) for k in ['quick.py','PILOT.md','space546.py','world546.py','use546.py','exclusive.py','policy546.dll','before.json']})
 with Pool(11,initializer=init) as p:
  tr=gather(p,'bt',bdata,[(i,True) for i in range(3072)])
  b=fitB(tr);put('bfit.json',b)
  ev=gather(p,'bv',bdata,[(i,False) for i in range(768)])
  save('B',beval(ev,lambda z,p,Q:E.project(p,z,b)))
  ar=gather(p,'at',atrain,range(2048));put('afit.json',fitA(ar))
 with Pool(11,initializer=init,initargs=('afit.json',)) as p:
  ev=gather(p,'av',agroup,[(i,20) for i in range(512)])
  save('A',aeval(ev))
