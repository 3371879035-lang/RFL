"""Blind diagnostic: public paths already executed, no question/decision returned to the field."""
from policy445 import *
from archive443 import da_raw
K=('context','pool','shuffled','quarter')
def part(i):
 m=Models().m;o=W/'blind';p=o/f'raw_{i}.jsonl.gz';dp=o/f'data_{i}.npz'
 with np.load(dp) as f:d={k:f[k] for k in ('rt','rules','question','on','prior','first','y','mem')}
 n=len(d['rt']);gain=np.zeros((n,2,4,2));base=np.zeros_like(gain);obs=np.zeros((n,2,4,2,24));hist=np.zeros_like(gain);err=np.zeros_like(gain);nz=np.zeros((n,2,4),'i4');ix=-1
 with gzip.open(p,'rb') as fp:
  for line in fp:
   tag,v=json.loads(line)
   if tag=='case':
    ix+=1;assert v['root']==d['rt'][ix];qs={};pars_live={}
    for b in (0,1):
     I=d['first'][ix,b,0];target=d['y'][ix,b,1::2].mean(0).astype(float);res=target-target[I]-d['prior'][ix,b];st=d['mem'][ix,b,0];qs[b]=[]
     for j,(key,kk) in enumerate(zip(K,(0,2,3,4))):
      if not d['on'][ix,b,j]:continue
      qi,a,c=d['question'][ix,b,kk];desc=descriptor(qi,d['rules'][ix]);params=[]
      for lab in ('L','D'):
       muX=m[key+lab+'X'][st,qi];muR=m[key+lab+'R'][st,qi];B0=m[key+lab+'B'][st,qi];theta=B0[:,a]-B0[:,c];e0=res[a]-res[c]-(muR[a]-muR[c]);params.append((theta,float(muX@theta),float(e0)))
      qs[b].append((j,desc,params))
      pars_live[b,j]=params
   elif tag=='branch':branch=int(v)
   elif tag=='proposal' and v[1]:
    name=v[0];j=('reform','pool','mislinked','quarter').index(name);cert=v[3]
    for k,cut in enumerate((cert['L'][1],cert['q'][2])):
     th,mu,e0=pars_live[branch,j][k];hist[ix,branch,j,k]=float(cut)*np.linalg.norm(th)-mu;err[ix,branch,j,k]=e0
   if tag!='future':continue
   b,t,raw=v
   if (t-200)%2:continue
   for j,(a,c,tm,end),pars in qs[b]:
    A=raw['ctrl'][str(a)];C=raw['ctrl'][str(c)];x=sreceipt(A,tm,end);y=da_raw(tm,end,A,C)
    for k,(z,(th,mu,e0)) in enumerate(zip((x,y),pars)):
     pr=float(z@th-mu);gain[ix,b,j,k]+=2*e0*pr-pr*pr;base[ix,b,j,k]+=e0**2;obs[ix,b,j,k,(t-200)//2]=pr
    nz[ix,b,j]+=1
 assert ix+1==n and np.array_equal(nz,24*d['on']);step={str(k):(err-hist)**2-((err[...,None]-obs.reshape(*err.shape,24//k,k).mean(-1))**2).mean(-1) for k in (1,2,4,8,24)}
 noise=obs.var(-1);assert np.max(np.abs(step['24']-step['1']-noise))<1e-10
 return dict(rt=d['rt'],on=d['on'],gain=gain/24,base=base/24,st=d['mem'][...,0],noise=noise,**step)
def main():
 with ProcessPoolExecutor(8) as pp:rs=list(pp.map(part,range(8)))
 d={k:np.concatenate([r[k] for r in rs]) for k in rs[0]};rt=d['rt'];ur,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);ix=np.random.default_rng(4458301).integers(len(ur),size=(3000,len(ur)))
 def stat(x):
  cs=np.bincount(iv,weights=x.mean(1)/ct[iv]);return [float(cs.mean()),*np.quantile(cs[ix].mean(1),(.025,.975)).tolist()]
 out={'unit':'1000 x reduction in squared heldout contrast-residual error; new proposal fallbacks count zero; positive is better','predictions':{},'pair':{}}
 for j,key in enumerate(K):
  g=d['gain'][:,:,j];theta=d['on'][:,:,j];out['predictions'][key]=dict(n=int(theta.sum()),left=stat(1000*g[:,:,0]),paired=stat(1000*g[:,:,1]),avg=stat(1000*g.mean(-1)),baseline_on_changed=d['base'][:,:,j][theta].mean(0).tolist() if theta.any() else None,against_free_history={k:dict(left=stat(1000*d[k][:,:,j,0]),paired=stat(1000*d[k][:,:,j,1]),avg=stat(1000*d[k][:,:,j].mean(-1))) for k in ('1','2','4','8','24','noise')})
 for j in (1,2,3):out['pair']['context-'+K[j]]=stat(1000*(d['gain'][:,:,0]-d['gain'][:,:,j]).mean(-1))
 wr(W/'transfer.json',out);print(enc(out),flush=True)
if __name__=='__main__':main()

