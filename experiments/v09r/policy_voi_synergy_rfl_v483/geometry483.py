"""Features on observed A, not on any hypothetical successor."""
from world483 import *
def geometry(z,opts,d):
 t,h=np.array([d[q] for q in opts],int).T
 rows=z['spatial'];a=rows[t];u=dirs[h%8];v=dirs[a[:,4]%8];xy=a[:,:2];end=np.array(z['path'][-1])
 reach=a[np.arange(len(t)),13+h%8];dist=np.max(abs(xy-end),1)
 lag=rows[np.maximum(t-1,0)]
 def vec(data):
  return np.c_[np.sum(data*u,1),np.sum(data*v,1),np.abs(data).max(1)]
 parts=[np.c_[t/256,(z['n']-t)/256,reach/7,np.sum(u*v,1),h>=8,a[:,4]>=8,a[:,5:7],np.minimum(a[:,22],11)/11,a[:,21],(dist<=3),(dist<=10)],vec(end-xy)/32]
 for j in [7,10]:
  vis=lag[:,j+2]*(t>0)
  parts.extend([vec(lag[:,j:j+2]*vis[:,None])/10,vis])
 for dt in (4,16,48):
  later=rows[np.minimum(t+dt,len(rows)-1)]
  parts.extend([vec(later[:,:2]-xy)/dt,later[:,21],np.minimum(later[:,22],11)/11])
 for dd in (1,3,6):
  pos=xy+u*dd;parts.extend([np.abs(pos-end).max(1)<dist,reach>=dd])
 parts.extend([a[:,26]>0,a[:,23],lag[:,24]/50,lag[:,25]/32])
 return np.column_stack(parts).astype('f')
