from questions446 import *
from archive443 import da_raw
from evaluate446 import RootMeans
def one(i):
 o=BASE/'blind';p=o/f'raw_{i}.jsonl.gz';dp=o/f'data_{i}.npz';m=rd(o/f'exit_{i}.json');assert dig(p)==m['raw'] and dig(dp)==m['data'];bank=Bank()
 with np.load(dp) as f:d={k:f[k] for k in ('rt','q','origin','freeL','freeD','prior','first','E','y','rules')}
 n=len(d['rt']);gain=np.zeros((n,2,4,5,2));long=np.zeros_like(gain);nread=np.zeros((n,2,4),'i4');ix=-1
 with gzip.open(p,'rb') as fp:
  for line in fp:
   if line.startswith(b'["case"'):
    _,v=json.loads(line);ix+=1;assert d['rt'][ix]==v['root'];obs={};sm=np.zeros((2,4,5,2))
    for b in (0,1):
     yy=d['y'][ix,b,1::2].mean(0);H=d['prior'][ix,b];E=d['E'][ix,b];E0=E.copy();E0[:,2:]=0
     for k in range(4):
      active=int(d['origin'][ix,b,k]);qi,a,c=d['q'][ix,b,k];dc=descriptor(qi,d['rules'][ix]);e=float((yy[a]-yy[c])-(H[a]-H[c]));pars=[]
      if active<0:continue
      for lab in ('L','D'):
       mu=d['free'+lab][ix,b,qi].astype(float);th=np.stack([bank.weights(lab,j,qi,E if j<4 else E0,a,c) if j<4 else bank.weights(lab,1,qi,E0,a,c) for j in range(5)])
       pars.append((th,mu))
      obs[b,k]=dc,e,pars
    continue
   if not line.startswith(b'["future"'):continue
   _,(b,t,pf)=json.loads(line)
   if (t-220)%2:continue
   for k in range(4):
    if (b,k) not in obs:continue
    (a,c,tm,en),e,pars=obs[b,k];rawA=pf['ctrl'][str(a)];rawC=pf['ctrl'][str(c)];x=sreceipt(rawA,tm,en);y=da_raw(tm,en,rawA,rawC)
    for j,(row,(theta,mu)) in enumerate(zip((x,y),pars)):
     pr=theta@(np.asarray(row)-mu);gain[ix,b,k,:,j]+=2*e*pr-pr*pr;sm[b,k,:,j]+=pr
     if t==266:
      u=sm[b,k,:,j]/24;long[ix,b,k,:,j]=2*e*u-u*u
    nread[ix,b,k]+=1
 assert ix+1==n and np.array_equal(nread,24*(d['origin']>=0));return dict(rt=d['rt'],gain=gain/24,long=long,origin=d['origin'],rev=(d['first'][...,0]!=d['first'][...,3])&(d['E'][...,0,0]>0),real=(d['E'][...,0,0]>0))
def main():
 with ProcessPoolExecutor(8) as pp:rs=list(pp.map(one,range(8)))
 d={k:np.concatenate([r[k] for r in rs]) for k in rs[0]};S=RootMeans(d['rt']);stat=lambda z:S.stat(z*1000);summary={};cross={};difference={};g=d['gain'];h=d['long'];origin=d['origin'];sel=np.maximum(0,origin);ix=np.indices(origin.shape);actual=g[ix[0],ix[1],ix[2],sel];hactual=h[ix[0],ix[1],ix[2],sel]
 for k,nm in enumerate(KEYS):
  a=actual[:,:,k];la=hactual[:,:,k];summary[nm]=dict(defined=int((origin[:,:,k]>=0).sum()),own=int((origin[:,:,k]==k).sum()),left=stat(a[...,0]),paired=stat(a[...,1]),avg=stat(a.mean(-1)),avg_24=stat(la.mean(-1)),same_question_minus_pooled_reader=stat((a-g[:,:,k,0]).mean(-1)),same_question_minus_muted_specific=stat((a-g[:,:,k,4]).mean(-1)))
  cross[nm]={nm0:stat(g[:,:,k,j].mean(-1)) for j,nm0 in enumerate((*KEYS,'same_weights_muted_innovation'))}
 for k in (0,2,3):difference['innovation-'+KEYS[k]]=stat((actual[:,:,1]-actual[:,:,k]).mean(-1))
 dr=(actual[:,:,1]-g[:,:,1,0]).mean(-1);detail={}
 for k,mask in [('actual_reversal',d['rev']),('first_trial_confirmed_preference',d['real']&~d['rev'])]:
  # Descriptive mean on exposed visits; denominator not a count of independent roots.
  if mask.any():detail[k]=dict(n=int(mask.sum()),paired_increment_per1000=float(1000*dr[mask].mean()))
 rec=dict(unit='1000 times reduction of squared error vs free current-history expectation; future odd labels/even prefixes; no execution-time access',recipe=summary,same_question_by_reader=cross,linked_minus_other_chosen=difference,subset_descriptive=detail);wr(BASE/'prediction.json',rec);print(enc(summary['innovation']),flush=True)
if __name__=='__main__':main()

