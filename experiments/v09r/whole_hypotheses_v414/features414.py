import numpy as np
OUT=16;DU=np.r_[np.repeat(np.arange(-2,3),3),0];DG=np.r_[np.tile(np.arange(-1,2),5),0]
def symbol(y):
 c,u,g=y;return 15 if u==0 and g==0 and c==3 else (int(u)+2)*3+int(g)+1
def programs(opts):
 return [(i,) for i in range(len(opts))]+[tuple(sorted((i,j),key=lambda a:opts[a][0])) for i in range(len(opts)) for j in range(i+1,len(opts)) if opts[i][0]!=opts[j][0]]
def encode(tr,g,opts,ps):
 ob=np.array([a[0][1:9] for a in tr],float);v=np.tanh(ob/4);n=len(tr)
 ctx=np.r_[float(g!=1),n/20,v[4],v[-1],v.mean(0),v.std(0)]
 a=np.array(opts,int);t,from_,to=a.T;E=np.eye(4)
 loc=np.column_stack((t/16,t/max(1,n-1),E[from_],E[to],v[t],np.tanh((ob[t]-ob[t-1])/3)))
 X=[]
 for prog in ps:
  i=prog[0];pair=len(prog)==2;j=prog[-1];ex=loc[j] if pair else np.zeros(loc.shape[1])
  X.append(np.r_[loc[i],ex,float(pair),((t[j]-t[i])/16 if pair else 0),float(pair and from_[j]==from_[i]),float(pair and to[i]==from_[j])])
 return ctx.astype('float32'),np.asarray(X,'float32')

