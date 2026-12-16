"""Post-stop diagnosis of support mismatch. These fits are NOT used to grade the study."""
from audit546 import *
from est546 import regression
Z=np.load('dev/mem_r.npy');Z=Z[(Z[:,1]==1)&(Z[:,2]==1)]
x=Z[:,7:];y=Z[:,3]
w=np.array(read('dev/memory.json')['r']['rules'][1]['w'])[:,0]
# terminal label is independent of cost; suppress left in train AND test
def zero(X):
 q=X.copy();q[:,1]=0
 return q
mask=(x[:,3]==.1) & (Z[:,0]%2==1)
fits=dict(locked=w,without_steps=regression(zero(x),y),carry_first=regression(zero(x[mask]),y[mask]))
out=dict(n=len(y),train_left=ci(x[:,1]),range=[x[:,1].min(),x[:,1].max()],num_first=int(mask.sum()),coef=float(w[1]),positive=int((x@w>0).sum()),positive_zero=int((zero(x)@w>0).sum()))
samples=[(a,b) for a,b in zip(gz('dev/commit1.gz'),gz('dev/grade1.gz'),strict=True)]
for lab in ('changed','stable'):
 for key in ('all','strict','verified','other'):
  z=[];v=[]
  for a,b in samples:
   if key!='all' and not all(sum(u)>=4 and sum(t)<=2 for u,t in b['evidence']):continue
   if key in ('verified','other') and bool(a['changed_invalid'][1])!=(key=='verified'):continue
   if lab+'_mem' not in a:continue
   m=a[lab+'_mem'];M=m['M'];O=m['O']
   if M==O:continue
   z.append(m['z'])
   if lab=='changed':
    g=np.array([sum(o['confirm']) for o in b['options']]);g-=g[0]
    v.append([g[M],g[O]])
   else:v.append([int(M!=0),int(O!=0)])
  z=np.array(z);v=np.array(v);assert not z[:,1].any()
  res=dict(n=len(z),M=int(v[:,0].sum()),local=int(v[:,1].sum()),shift=((z.mean(0)-x.mean(0))*w).tolist())
  for k,t in fits.items():
   s=z@t
   res[k]=dict(pred=ci(s),min=s.min(),max=s.max(),allow=int((s>0).sum()),utility=int(np.where(s>0,v[:,0],v[:,1]).sum()),gain=ci((s>0)*(v[:,0]-v[:,1])))
  out[lab+'_'+key]=res
print({k:out[k] for k in ('train_left','range','num_first','positive','positive_zero')})
for k in out:
 if '_' in k and k.split('_')[0] in ('changed','stable'):
  g=out[k];print(k,g['n'],g['M'],g['local'],[(g[j]['allow'],g[j]['utility']) for j in fits])
Path('distribution.json').write_text(json.dumps(out,allow_nan=False,indent=1))
