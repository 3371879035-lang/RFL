from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
P=Path(__file__).resolve().parent;S=P.parent/'sleep_lessons_v407';sys.path.insert(0,str(S));BANK=S/'prior_precision'/'feedback407b'
from decision408 import Case,Fit,shape
from learner407 import design,model
import numpy as np,gzip,json,hashlib
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
def j(p):return json.loads(p.read_bytes())
def put(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,default=lambda a:a.tolist(),allow_nan=False,indent=1)
class View:
 def __init__(self,i,k):
  with np.load(BANK/f'{i}_{k}.npz') as f:self.w,self.h,self.x,self.y=[f[z] for z in ('warm','history','X','Y')]
  self.pr=np.load(BANK/f'{i}_{k}_inverse.npy')
 def read(self,roots):
  ix={h:n for n,h in enumerate(self.h)};ids=[ix[a] for a in roots];c=self.x[ids];d=self.y[ids];self.W=self.w+self.pr@c.T@np.linalg.solve(np.eye(len(c))+c@self.pr@c.T,d-c@self.w)
 def case(self,tr,g,opts,q):
  x=design(tr,g,opts);p,v=model(self.W,x);return Case(x,p,v,opts,q)
def issued(d):
 # Only parse the original first trajectory, task identity/goal, and pre-diagnostic options. Ignore all other lines.
 ctx={};old={};questions={}
 with gzip.open(d/'native.jsonl.gz','rb') as f:
  for line in f:
   if b',"context",' in line:
    a=json.loads(line);ctx[a[0],a[3]]=a[4:6]
   elif b',"first","episode",' in line:
    a=json.loads(line);assert a[5]==-1;old[a[0],a[4]]=a[9]
   elif b',"issue_diagnostic","query",' in line:
    a=json.loads(line);questions[a[0],a[3]]=a[4:6]
 return ctx,old,questions
def fitlock(arg):
 out,dst,i=arg;learn={k:Fit(shape()[0]) for k in 'UT'};banks={k:View(i,k) for k in 'UT'};cap=out/'capture'/str(i);nroot=0;null=[0,0,0]
 for d in sorted(cap.glob('*_practice')):
  ctx,old,qs=issued(d);course=j(d/'cards.json')
  for k in 'UT':
   banks[k].read(course[k]);batch=[]
   for r in j(d/(k+'_cases.json')):
    if 'q' not in r:continue
    h=r['h'];a=r['aa']['explore'];b=r['alt']['explore'];opts,q=qs[k,h];cs=banks[k].case(old[k,h],ctx[k,h][1],opts,q)
    target=np.mean([[v['y'][str(jj)][1] for jj in range(4)] for v in r['future']],axis=0);h0=[(q,null)];h1=h0+[(a,null)]
    for H,ids in ((h0,range(4)),(h1,range(4)),(h1+[(a,null)],[a]),(h1+[(b,null)],[a,b])):
     batch.append(cs.training_rows(H,target,ids,.25,False))
    nroot+=1
   learn[k].update(batch)
 path=dst/f'{i}_estimator.npz'
 with path.open('xb') as f:np.savez_compressed(f,**{k:v.w for k,v in learn.items()})
 picks={}
 for d in sorted(cap.glob('*_blind')):
  ctx,old,qs=issued(d);course=j(d/'cards.json');picks[d.name]={}
  for k in 'UT':
   banks[k].read(course[k]);picks[d.name][k]={}
   for (tr,h),(opts,q) in qs.items():
    if tr!=k:continue
    rt,g=ctx[k,h];cs=banks[k].case(old[k,h],g,opts,q);v=cs.ranking([(q,null)],learn[k],False)
    picks[d.name][k][str(h)]={'rt':rt,'first':int(np.argmax(v)),'scores':v}
 put(dst/f'{i}_locked.json',{'training_roots':nroot,'choices':picks});return i
def score(out,dst,ids):
 total=Counter();sums=defaultdict(Counter);source=[]
 for i in ids:
  cap=out/'capture'/str(i);pp=j(dst/f'{i}_locked.json')['choices'];counts=Counter();ranks=defaultdict(Counter)
  for wave,by in pp.items():
   for k in 'UT':
    for r in j(cap/wave/(k+'_cases.json')):
     if 'q' not in r:continue
     z=by[k][str(r['h'])];assert z['rt']==r['rt'];ys=np.array([[v['y'][str(j)][1] for j in range(4)] for v in r['future']])
     full=ys.mean(0);odd=ys[::2].mean(0);even=ys[1::2].mean(0);counts['n']+=1
     counts['any_full']+=int(max(full)>0);counts['odd_possible']+=int(max(odd)>0);counts['even_possible']+=int(max(even)>0);counts['same_pos_both']+=int(any((odd>0)&(even>0)))
     if max(odd)>0:
      oy=even[int(np.argmax(odd))];counts['odd_winner_reproduced']+=int(oy>0);counts['odd_winner_opposite']+=int(oy<0);counts['odd_winner_even_sum']+=oy
     if max(even)>0:
      ox=odd[int(np.argmax(even))];counts['even_winner_reproduced']+=int(ox>0)
     gains=lambda y,n:float(y[r['keep'][n]]) if r['keep'][n]>=0 else 0.
     ds=[gains(v,'repeat')-gains(v,'switch') for v in (odd,even)]
     counts['odd_decisive']+=int(ds[0]!=0);counts['odd_even_same']+=int(ds[0]*ds[1]>0);counts['odd_even_opposite']+=int(ds[0]*ds[1]<0);counts['odd_decisive_even_ties']+=int(ds[0]!=0 and ds[1]==0)
     counts['adaptive_minus_constant_odd']+=gains(odd,'adaptive')-gains(odd,'constant');counts['adaptive_minus_constant_even']+=gains(even,'adaptive')-gains(even,'constant')
     a={'masked':z['first'],'full':r['aa']['full'],'end':r['aa']['end'],'old':r['oldnom']}
     for key,v in a.items():
      ss=ranks[key];ss['n']+=1;ss['positive']+=int(full[v]>0);ss['negative']+=int(full[v]<0);ss['u']+=full[v];ss['changed_vs_mask']+=int(v!=z['first']);ss['u_vs_mask']+=full[v]-full[z['first']];ss['win_vs_mask']+=int(full[v]>full[z['first']]);ss['loss_vs_mask']+=int(full[v]<full[z['first']])
  total.update(counts)
  for k,v in ranks.items():sums[k].update(v)
  source.append({'i':i,'stability':counts,'nomination':ranks})
 put(dst/'results.json',dict(stability=total,nomination=sums,sources=source));print(json.dumps(dict(stability=total,nomination=sums)))
def main():
 out=P/sys.argv[1];dst=P/sys.argv[2];s=j(out/'start.json')['sources']
 if sys.argv[3]=='issue':
  dst.mkdir()
  with ProcessPoolExecutor(min(8,len(s))) as ex:assert list(ex.map(fitlock,[(out,dst,i) for i in s]))==s
 elif sys.argv[3]=='score':score(out,dst,s)
 else:raise ValueError()
if __name__=='__main__':main()

