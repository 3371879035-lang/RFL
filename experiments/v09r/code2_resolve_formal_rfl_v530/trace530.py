"""Exploratory only: fixed diag (96 clusters); first divergent common-history action and end-of-block paired evaluation."""
from stats528 import *
from scipy.stats import t
def limited():
 p=raw('diag.plan');g=raw('diag.grade');vals={}
 for kind in ('repeat','all','empty','double'):
  data=[];ids=[]
  for a,y in zip(p,g):
   if kind=='repeat' and not a['repeat']:continue
   if kind=='empty' and a['length']!=0:continue
   if kind=='double' and a['length']!=2:continue
   n=len(a['Q']);i=a['pick'];f=(y[:,:16]==3).sum(1);k=f[:n].argmax();l=f.argmax()
   v=a['v'].copy();v[0]=0
   ok=a['p'][:,2]>=a['p'][0,2];tgt=np.where(ok,f[:n],-1).argmax()
   picks=[0,i,v.argmax(),a['p'][:,0].argmax(),a['p'][:,2].argmax(),tgt,k,l]
   data.append(np.stack([np.bincount(y[j,16:],minlength=4) for j2,j in enumerate(picks)])/16)
   ids.append(a['r'])
  x=np.array(data);keys=sorted(set(ids));N=len(keys)
  def effect(v):
   mean=v.mean()
   resid=np.array([(v[np.array(ids)==r]-mean).sum() for r in keys])
   se=(N/(N-1)*(resid**2).sum())**.5/len(ids);h=se*t.ppf(.975,N-1)
   return [mean,mean-h,mean+h]
  pairs={}
  for i,j,k in [(1,0,'select_vs_stay'),(2,1,'no_guard'),(3,1,'time'),(4,1,'joint'),(6,5,'allow_cut'),(6,1,'ranking_gap'),(7,6,'extension')]:
   z=x[:,i]-x[:,j];pairs[k]=dict(dual=effect(z[:,3]),damage=effect(z[:,0]+z[:,1]),late=effect(z[:,0]+z[:,2]))
  vals[kind]=dict(n=len(x),roots=N,effects=pairs)
 return vals
def main():
 p=raw('stream.plan');g=raw('stream.grade');out={}
 for idx,a in enumerate('rsd'):
  matrices=np.zeros((3,4,4),int);ix=idx*2
  first=[];M=np.zeros((4,4),int)
  for row,(Y,laws) in zip(p,g):
   base,new=row[ix:ix+2]
   for j,(b,h) in enumerate(zip(base['blocks'],new['blocks'])):
    if b['log']==h['log']:continue
    k=next(i for i,(v,u) in enumerate(zip(b['log'],h['log'])) if v!=u)
    q,f,_=b['log'][k-1];q1,v1,_=b['log'][k];q2,v2,_=h['log'][k]
    assert k and f['bit']==2 and len(q) in (0,2)
    if v1['bit']!=None and v2['bit']!=None:matrices[len(q),v1['bit'],v2['bit']]+=1
    np.add.at(M,(Y[ix,j],Y[ix+1,j]),1)
    first.append([len(q),j,k,int(v1['bit']==None or v2['bit']==None),b['loss']-h['loss'],int((Y[ix+1,j]==3).sum()-(Y[ix,j]==3).sum())])
    break
  v=np.array(first)
  out[a]=dict(affected=len(first),by_len=np.bincount(v[:,0],minlength=3),censored=v[:,3].sum(),immediate=matrices,final=M,failures_saved=ci(v[:,4]),extra_dual=ci(v[:,5]))
 return out
if __name__=='__main__':
 save('diagnostic_contrasts.json',limited())
 if Path('pilot.finish').exists():save('first_change.json',main())
