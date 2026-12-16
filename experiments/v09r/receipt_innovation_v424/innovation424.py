from report424 import *
from train424 import load_data
from card424 import loadall
from actor424 import propensity,after,project
# All methods are on exactly the same question. The third component is candidate q versus incumbent if distinct.
def margins(v,q,b):
 v=np.asarray(v);out=[v[...,q]]
 if b==1-q:out.extend((v[...,b],v[...,q]-v[...,b]))
 return np.stack(out,-1)
def acc(rows):
 res={}
 for q,b,fs,Y,vals,fac in rows:
  yy=margins(Y,q,b);F=np.asarray(fs).reshape(-1)
  for name,l,r in [('full--unread','full','unread'),('read5--unread','read5','unread'),('read8--read5','read8','read5'),('full--read8','full','read8'),('full--matched','full','matched')] :
   if l not in vals or r not in vals:continue
   a=margins(vals[l],q,b).reshape(len(F),-1);v=margins(vals[r],q,b).reshape(len(F),-1);d=a-v;E=F@np.mean(d*d,-1);C=F@np.mean((yy-v)*d,-1);G=F@np.mean((yy-v)**2-(yy-a)**2,-1);cross=(fac*np.mean((F@d)**2)-E)/(fac-1) if fac>1 else 0;h=res.setdefault(name,np.zeros(5));h+=np.array([1.,E,C,G,cross])
 doc={}
 for nm,(n,E,C,G,cross) in res.items():
  assert abs(G-(2*C-E))<2e-5*max(1,n);doc[nm]=dict(n=int(n),direction_2C=2*C/n,size_E=E/n,mse_reduction=G/n,descriptive_scale=C/E if E>0 else None,cross_restart_product=cross/n if fac>1 else None)
 return doc
def prac(o):
 d=load_data();_,_,ws,*_=loadall();ii=np.flatnonzero((d['w']%5==4)&(d['fund']>0));ret=[]
 for t in ii:
  x,ma,h,sg,m=(d[k][t] for k in ('x','mass0','hist','sg','m'));p=propensity(x,ma,ws['p']);q=int(d['q'][t]);v=after(x,p,h,sg,m,ws['full'],'full');u=np.broadcast_to(m,v[q].shape);vs=dict(full=v[q],read8=project(v,p,'typed')[q],read5=project(v,p,'sign')[q],unread=u);ret.append((q,int(d['base'][t]),d['F'][t,q],d['Y'][t],vs,6))
 dest=o/'validation_innovations.json';dump(dest,dict(complete=True,selection_sample=True,anchors=len(ii),rule=sha(P24/'INNOVATION_CHECK.md'),result=acc(ret)));print(len(ii))
def exam(o):
 rr=allrows(o);ret={}
 for i,n in enumerate(('open','supported')):
  z=[(r['q'],r['base'],[1.],np.asarray(r['fold_half']).sum(0)/32,r['pred'],1) for r in rr if r['inc']==i]
  if z:ret[n]=acc(z)
 dump(o/'innovations.json',dict(complete=True,result=ret,source=sha(o/'audit.json'),rule=sha(P24/'INNOVATION_CHECK.md')));print(ret['open'])
if __name__=='__main__':
 if sys.argv[1]=='practice':prac(P24/'fit2')
 else:exam(P24/sys.argv[1])
