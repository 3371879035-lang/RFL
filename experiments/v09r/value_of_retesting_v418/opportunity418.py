"""A missed-opportunity diagnostic on practice validation panels (not the blind stream).
For every possible second choice there are three actually executed alternative disturbances.
Aggregate tape pairings within a root before interpreting case counts."""
from source418 import *
from actor418 import embedding,prediction,views,value_features,getv,sym
from collections import defaultdict
def account(rows):
 if not rows:return {'entries':0}
 a=np.asarray(rows);return dict(entries=len(a),estimated=float(a[:,0].mean()),realized=float(a[:,1].mean()),other_test=float(a[:,2].mean()),prefer_worse=int((a[:,1]<a[:,2]-1e-12).sum()),prefer_better=int((a[:,1]>a[:,2]+1e-12).sum()),tie=int((abs(a[:,1]-a[:,2])<=1e-12).sum()),possible_change_fraction=float(a[:,3].mean()),mean_income_if_masked=float(a[:,4].mean()))
def go():
 fit=F/'fit1';prod=read(fit/'exit.json');fold=[dict(np.load(fit/r['best']['path'])) for r in prod['folds']];zc=dict(np.load(fit/'critic.npz'));en=dict(np.load(weights417(False)));panels=defaultdict(list);cases=Counter()
 for sh in read(F/'practice1'/'audit.json')['workers']:
  i=sh['i']
  with np.load(F/'practice1'/f'data_{i}.npz') as z:
   ix=z['wave']%8==7;rt=z['root'][ix];px=z['px'][ix];inc=z['inc'][ix];x=embedding(en,rt,px,z['stats'][ix],inc);O=sym(z['obs'][ix]);Y=z['Y'][ix].mean(1);ww=z['wave'][ix];kk=z['track'][ix]
  if not len(x):continue
  ps,ls=zip(*(prediction(w,x) for w in fold));pr=np.concatenate(ps,1)/2;L=np.concatenate(ls,1);I=np.arange(len(x))
  def inspect(H):
   q=views(pr,L,inc,H);v=value_features(q,inc,H);return q,q['ev']+((v-zc['m'])/zc['s'])@zc['b']
  q,g=inspect([]);first=g.argmax(1);cases.update(open=int((inc==0).sum()),supported=int(inc.sum()))
  for t in range(4):
   H=[(first,O[I,t,first])];v,g=inspect(H);bestg=g.argmax(1);U0=getv(Y,v['old']);opt=np.zeros((len(x),2));flip=opt.copy();mask=opt.copy()
   for j in (0,1):
    mask[:,j]=getv(Y,v['pre'][:,j])-U0
    for t2 in range(4):
     if t==t2:continue
     jj=v['route'][I,j,O[:,t2,j]];opt[:,j]+=(getv(Y,jj)-U0)/3;flip[:,j]+=(jj!=v['pre'][:,j])/3
   for h in I:
    j=bestg[h];panels[i,int(ww[h]),int(kk[h]),int(inc[h]),t].append([g[h,j],opt[h,j],opt[h,1-j],flip[h,j],mask[h,j]])
 result={'cases':dict(cases),'interpretation':'实践留出板；同一案例的4个先试情形不当成4个独立案例；两个试法与后续扰动均有实际回放，不代表知道真实原因。'}
 for k,ic in [('open',0),('supported',1)]:
  sell=[];rest=[];nonpos=[];allrows=[]
  for (_,_,_,inc,_),lst in panels.items():
   if inc!=ic:continue
   l=sorted(lst,reverse=True,key=lambda q:q[0]);n=min(len(l)//4,sum(a[0]>0 for a in l));sell.extend(l[:n]);rest.extend(l[n:]);nonpos.extend(a for a in l if a[0]<=0);allrows.extend(l)
  result[k]={s:account(a) for s,a in [('selected',sell),('unchosen_at_quarter_budget',rest),('predicted_nonpositive',nonpos),('all',allrows)]}
 dump(fit/'practice_opportunity.json',result);print(result)
if __name__=='__main__':go()

