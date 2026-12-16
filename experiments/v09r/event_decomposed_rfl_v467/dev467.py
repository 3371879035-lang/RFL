from trials467 import *
from collections import Counter
from scipy.stats import t
def gate(groups):
 nroot=len(groups);assert nroot==96
 rates=[];nr=nc=nt=ne=early=0;directions=Counter();anchors=Counter();bitpairs=Counter()
 for g in groups:
  p=g['pre']['first'];rep=changed=cnt=0
  if p['pg']:
   q,_,_,d,_=p['pg'][0];directions[f'{q}->{d}']+=1;early+=p['pointer']<10;anchors[str(p['pointer'])]+=1
  for row in g['rows']:
   a=row['old'];b=row['tested'];after=b['bit'];bitpairs[str((a['bit'],after))]+=1
   f=a['bit']==0 and after in (1,2) and a['loss'][0 if after==2 else 1] is not None
   ch=row['second']['true']['pg']!=row['second']['shuffle']['pg'];rep+=int(f);changed+=int(ch and f);cnt+=ch
  nr+=rep>0;nc+=changed>0;nt+=rep;ne+=cnt;rates.append(cnt/4)
 lower=float(np.mean(rates)-t.ppf(.95,nroot-1)*np.std(rates,ddof=1)/np.sqrt(nroot));modal=max(directions.values(),default=96)/max(1,sum(directions.values()))
 return dict(passed=bool(nr>=8 and nc>=4 and lower>.1 and modal<=.85 and early>=20),local_roots=nr,local_receipts=nt,local_changed_roots=nc,changed_receipts=ne,disagreement_lower=lower,modal=modal,early=early,directions=dict(directions),anchors=dict(anchors),bitpairs=dict(bitpairs))
def worker(arg):
 global NET
 r,k=arg
 if 'NET' not in globals():NET=loadnet('short'+str(k)+'_rfl.pt')
 return fold(r,NET)
if __name__=='__main__':
 import sys
 k=int(sys.argv[1]);rs=list(roots('probe'))[k*96:(k+1)*96];assert len(rs)==96
 with ProcessPoolExecutor(max_workers=5) as ex:z=list(ex.map(worker,[(r,k) for r in rs],chunksize=3))
 put(f'probe{k}.json',z);obj=gate(z);put(f'gate{k}.json',obj);print(js(obj))

