from history_lock import *
sys.path.insert(0,str(old))
from train544 import *
from audit544 import gz
from collections import defaultdict
import torch as T
T.set_num_threads(1)
folder=here/'dev'
wts={a:[weights(folder/f'{i}{a}2.npz') for i in range(3)] for a in ARMS}
stat=defaultdict(list)
def save(k,*values):stat[k].append([float(x) for x in values])
def tracew(w,x,t,temp=1):
 def lay(u,k):return u@w[k+'.weight'].T+w[k+'.bias']
 u=np.tanh(lay(x,'q'));v=np.tanh(lay(t,'t'))
 l=(u[:,None,:]*v).sum(2)/8/temp
 a=np.exp(l-l.max(1,keepdims=True));a/=a.sum(1,keepdims=True)
 b=(v*a[:,:,None]).sum(1)
 z=np.tanh(lay(np.c_[u,b,u*b],'z'))
 return a,z,lay(z,'o')
def inspect0():
 top={v['root'] for v in np.array_split(sorted([v for v in rd(here/'attribution.json')['dev']['all'] if v['locked']>0],key=lambda v:v['locked']),4)[3]}
 for row,y in zip(gz(folder/'commit0.gz'),gz(folder/'grade0.gz')):
  if 'a' not in row:continue
  r=row['r'];c=W.context(r)
  H=[packet(q,play(c,i,q),0) for i,q in enumerate([tuple(row['o'][0]),tuple(row['a'][0])])]
  if row.get('challenge',{}).get('key')=='local1':
   Q=list(map(tuple,row['menu']));j=row['challenge']['j'];x,t=inputs(H,Q,'r',0)
   p=predict(wts['r'],'r',H,Q,0)
   assert np.allclose(row['triplet'],p[:,[8,1,2]],atol=2e-6)
   key='Q4' if r in top else 'other'
   A=sum(u[2] for u in y['a'])
   save(key,A,A>=12,p[0,0]*24,p[j,0]*24,sum(y['challenge']),*p[j,[8,1,2,6,12]])
   for w in wts['r']:
    a,z,l=tracew(w,x,t)
    save(key+'_hidden',a[j,1],np.linalg.norm(z[j]),np.mean(abs(z[j])>.95),*l[j,[8,1,2,6,12]],*(l[j]-w['o.bias'])[[8,1,2]])
  if 'unseen' not in row:continue
  Q=list(map(tuple,row['unseen']));x,t=inputs(H,Q,'r',0);xp,tp=inputs(H[:1],Q,'r',0)
  target=np.mean(y['Y'],1);pre=predict(wts['r'],'r',H[:1],Q,0)[:,0]
  for variant in ['full','no_replay','no_proc','flat','no_summary_update','no_last_replay']:
   u=t.copy()
   if variant=='no_replay':u[...,61:]=0
   if variant=='no_proc':u[...,37:61]=0
   if variant=='no_last_replay':u[:,1,61:]=0
   P=[]
   for w in wts['r']:
    a,z,l=tracew(w,x,u,1e6 if variant=='flat' else 1)
    p=1/(1+np.exp(-l));base=net(w,xp,tp)[:,0];summ=u.copy();summ[...,37:]=0
    mid=base+p[:,13]*(net(w,x,summ)[:,0]-base) if variant!='no_summary_update' else base
    P.append(mid+p[:,14]*(p[:,0]-mid))
    if variant=='full':
     jump=l[:,0]-tracew(w,xp,tp)[2][:,0]
     save('att',a[:,1].mean(),a[:,1].std(),-(a*np.log(a)).sum(1).mean()/np.log(2),jump.var(),np.mean(jump**2),*p[:,13:15].mean(0))
   post=np.mean(P,0)
   if variant=='full':assert np.allclose(post,row['direct'],atol=1e-5)
   save(variant,np.var(pre-target)-np.var(post-target),np.var(post-pre),sum(y['Y'][post.argmax()])-sum(y['Y'][pre.argmax()]))
def inspect1():
 for row,y in zip(gz(folder/'commit1.gz'),gz(folder/'grade1.gz')):
  if not all(sum(x)>=4 and sum(z)<=2 for x,z in y['evidence']):continue
  r=row['r'];c=W.context(r)
  H=[]
  for i,u in enumerate(row['warm']):
   if u[2]!=None:
    q=tuple(u[0]);H.append(packet(q,play(c,i,q),0))
  q=tuple(row['old']);H=(H+[packet(q,play(W.context(r,0,1),60000,q),1)])[-10:]
  Q=list(map(tuple,row['changed'][2]));x,t=inputs(H,Q,'r',1)
  p=predict(wts['r'],'r',H,Q,1)
  assert np.allclose(p[:,[8,1,2]],row['changed'][4],atol=1e-5)
  if not row['changed_invalid'][1]:continue
  vals=np.array([sum(e['confirm']) for e in y['options']]);j=row['changed_nom']
  k=int(np.argmax([sum(e['discover']) for e in y['options']]))
  arm='seen' if r%2 else 'held'
  for w in wts['r']:
   aw,z,l=tracew(w,x,t)
   save('m3_'+arm,aw[j,-1],aw[j,:-1].sum(),p[0,7],p[j,0],vals[j]/16)
  for name in ['counts','prior','frame','replay']:
   X1=x.copy();T1=t.copy()
   if name=='counts':X1[:,29:32]=0
   if name=='prior':T1[:,-1,32]=0
   if name=='frame':T1[...,37:61]=0
   if name=='replay':T1[...,61:]=0
   pp=np.mean([net(w,X1,T1) for w in wts['r']],0)
   g=valueof(pp,'r');j1=1+np.argmax(g[1:]) if len(g)>1 else 0
   save(arm+name,j!=j1,abs(p[0,7]-pp[0,7]),np.std(g-valueof(p,'r')),vals[j1]-vals[j])
  save('rank_'+arm,vals[k]-vals[0],vals[j]-vals[0],j!=k)
inspect0();inspect1()
res={k:[len(v),np.mean(v,0).tolist(),np.sum(v,0).tolist()] for k,v in stat.items()}
Path('postwhite.json').write_text(json.dumps(res,indent=1))
