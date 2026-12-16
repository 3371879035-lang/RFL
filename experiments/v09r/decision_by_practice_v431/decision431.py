"""All ticket inputs visible at the end of t9. No IDs and no held results at inference."""
from binding431 import *
def context(a,v,ask,m,q,g,d,e6,e7,old,z8,z9):
 p=np.asarray(a['r9']['full']);pv=np.asarray(v['p']);j=ask['choice']['j'];f=np.asarray(ask['choice']['by_K'])[:,m]
 return np.asarray([v['keep']-a['full'],int(g==1),q,d,e6,e7,int(old['winner'] is not None),old['full'],a['value'],abs(a['value']),v['value'],v['change'],*p[:2],*(pv-p)[:2],a['r8']['net'],a['r9']['net'],int(z8%16//4==g),int(z8%4==g),int(z9%16//4==g),int(z9%4==g),j//8,*[int(j%8==h) for h in range(7)],*[int(m==h) for h in range(3)],*f,ask['choice']['conditional_information']],dtype=float)
def with_extra(x,z):
 x=np.atleast_2d(x);z=np.broadcast_to(z,(len(x),))
 return np.column_stack((x,z,z>0,z<0,z*x[:,1],z*x[:,0],z*x[:,8],z*x[:,10],z*x[:,12],z*x[:,13]))
def weights(ids,st):
 w=np.zeros(len(ids))
 for s in np.unique(st):
  m=st==s;_,n,c=np.unique(ids[m],return_inverse=True,return_counts=True);v=1/c[n];w[m]=v/v.sum()
 return w/w.sum()
def fit_head(x,y,ids,st):
 w=weights(ids,st);mu=w@x;sig=np.sqrt(w@((x-mu)**2));sig=np.where(sig>1e-9,sig,1.);a=(x-mu)/sig;b=float(w@y);v=np.linalg.solve(a.T@(w[:,None]*a)+.25*np.eye(a.shape[1]),a.T@(w*(y-b)))
 return dict(mu=mu.tolist(),scale=sig.tolist(),b=b,v=v.tolist())
def pred(h,x):return ((np.atleast_2d(x)-h['mu'])/h['scale'])@h['v']+h['b']
def ticket(x,b,c,h):
 s=c-b
 if not s:return dict(b=b,c=c,eligible=False,now=b,table=[b]*5,request=False,direction=b)
 g0=float(s*pred(h['now'],x)[0]);gs=(s*pred(h['extra'],with_extra(np.repeat(x[None,:],5,axis=0),np.arange(-2,3)))).tolist();gain=float(pred(h['ask'],x)[0]);table=[c if t>0 else b for t in gs]
 return dict(b=b,c=c,eligible=True,now=c if g0>0 else b,g0=g0,g10=gs,table=table,expected_extra=gain,request=bool(gain>0 and len(set(table))>1),direction=c if h['direction'][str(s)]>0 else b)
def settle(t,net,ordinary_sum,rnd):
 req=t['request'];now=t['now'];always=t['table'][net+2] if t['eligible'] else now
 return dict(masked=t['b'],trusted=t['c'],random=rnd,direction=t['direction'],now=now,optional=t['table'][net+2] if req else now,always=always,simple_yoked=(int(net>0) if req and net else now),ordinary=int(ordinary_sum>0),ordinary_yoked=int(ordinary_sum+(net if req else 0)>0))
