"""Descriptive score diagnostics only. No training, policy access, simulated data or gate selection."""
from audit538 import *
correct={r['r']:r for r in read('actual_context538.json')}
from collections import defaultdict
def collect(folder):
 rows=defaultdict(list)
 def add(name,root,d,a,q,probs):
  n=len(d);pd,pc,pu=probs
  D=sum(d);C=sum(x!=y for x,y in zip(a,q));U=sum(y>x for x,y in zip(a,q))
  for field in ('all','held' if root%2==0 else 'familiar'):
   rows[(name,field)].append([root,n,D,C,U,pd,pc,pu,sum(a),sum(q)])
 def pairs(i):return zip(gz(folder/f'commit{i}.gz'),gz(folder/f'grade{i}.gz'),strict=True)
 for a,y in pairs(0):
  if 'a' not in a:continue
  A=np.array(y['a'])[:,2].tolist();r=a['r']
  if 'p' in a:
   for D,Y,P in zip(y['Du'],y['Y'],a['unseen_triplet'],strict=True):
    add('unseen',r,D,A,Y,P)
  if a['a'][0]!=a['q']:
   add('revised',r,y['D'],A,np.array(y['q'])[:,2].tolist(),a['triplet'][a['menu'].index(a['q'])])
 for a,y in pairs(1):
  q,h,Q,_,trip=a['changed']
  trip=correct[a['r']]['triplet']
  if q==a['old']:continue
  expired=all(sum(v)>=4 and sum(z)<=2 for v,z in y['evidence'])
  for group in ['changed','expired' if expired else 'others']:
   add(group,a['r'],y['D'],np.array(y['old'])[:,2].tolist(),np.array(y['changed'])[:,2].tolist(),trip[Q.index(q)])
 def summarize(cases):
  if not cases:return {}
  ids=[x[0] for x in cases];idx={r:i for i,r in enumerate(sorted(set(ids)))}
  n,d,c,u,p,q,v,a,b=np.array([x[1:] for x in cases],float).T
  out=dict(roots=len(idx),pairs=len(ids),tapes=int(sum(n)),incumbent_esc=sum(a)/sum(n),new_esc=sum(b)/sum(n))
  for k,den,actual,pred in (('D',n,d,p),('C_D',d,c,q),('U_C',c,u,v),('rescue_D',d,u,q*v),('break_D',d,c-u,q*(1-v)),('net',n,2*u-c,p*q*(2*v-1))):
   if not sum(den):continue
   err=pred*den-actual
   influence=np.bincount([idx[r] for r in ids],weights=err-den*sum(err)/sum(den))/sum(den)*len(idx)
   se=ci(influence)
   out[k]=dict(obs=sum(actual)/sum(den),pred=sum(pred*den)/sum(den),bias=sum(err)/sum(den),bias_halfwidth95=se['hi'])
  return out
 out={}
 for (k,f),rr in rows.items():
  out.setdefault(k,{})[f]=summarize(rr)
  if f=='all':
   for j,col in [('PC',6),('PU',7)]:
    s=sorted(rr,key=lambda x:x[col])
    out[k][j+'_quartiles']=[summarize(s[len(s)*i//4:len(s)*(i+1)//4]) for i in range(4)]
 return out
with open('calibration_diagnostic.json','x') as f:
 json.dump({s:collect(Path(s)) for s in ('dev','formal') if Path(s).exists()},f,indent=2,allow_nan=False)
