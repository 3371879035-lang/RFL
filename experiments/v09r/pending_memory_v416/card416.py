"""Public case representation, empirical whole-action retention. No simulator or judge labels."""
import numpy as np
def symbol(y):
 c,u,g=map(int,y);return 15 if u==0 and g==0 and c==3 else (u+2)*3+g+1
def entry(t,j,field='y'):
 d=t[field];return d[j] if j in d else d[str(j)]
def rec(t,j):return list(entry(t,j))+list(entry(t,j,'loc'))
def evidence(v):
 z=np.asarray(v);return np.r_[np.eye(16)[symbol(z[:3])],np.eye(4)[int(z[0])],z[1]/2,z[2],z[3:]].astype('float32')
def initial(ctx,x,r):
 f=r['f'];q,a,b=r['q'],r['a'],r['b'];menu=[f['pre'],f['other']];o=[rec(r[n],j) for n,j in zip(('one','two','three'),(q,a,b))];ss=symbol(o[1][:3]);gap=np.asarray(f['gap']);pr=np.asarray(f['mass']);hist=np.concatenate([evidence(v) for v in o]);stats=np.array([[sum(j==h for h in (q,a,b)),sum(v[1] for h,v in zip((q,a,b),o) if h==j)] for j in menu],int)
 pub=[]
 for jj,j in enumerate(menu):
  h=menu[1-jj];sign=2*jj-1;eq=np.array([j==q,j==a,j==b,h==q,h==a,h==b,q==a,q==b,b==a,jj],float)
  pub.append(np.r_[ctx,x[j],x[h],x[a],hist,eq,stats[jj],stats[1-jj],f['information'],pr[ss],sign*float(pr@gap),sign*gap[ss]])
 return np.asarray(pub,'float32'),stats
def keep(stats,actions,receipts,previous=-1):
 c=np.array(stats,int,copy=True);eligible=[False,False]
 for j,y in zip(actions,receipts):
  c[j]+=[1,int(y[1])];eligible[j]=True
 candidates=[i for i in range(2) if eligible[i] and c[i,1]>0];best=-1
 for k in ([previous] if previous in candidates else [])+[i for i in candidates if i!=previous]:
  if best<0 or c[k,1]*c[best,0]>c[best,1]*c[k,0]:best=k
 return int(best)
def state(base,stats,j,first=None,obs=None):
 # When first is known but obs absent this is the separately trained outcome-marginalized second decision, not a fake neutral receipt.
 mode=0 if first is None else 1 if obs is None else 2
 v=np.zeros(39,'float32') if obs is None else evidence(obs);k=-1 if obs is None else keep(stats,[first],[obs]);m=np.array([mode==0,mode==1,mode==2,first==j,first==1-j,k==j,k==1-j],float)
 return np.r_[base[j],m,v].astype('float32')

