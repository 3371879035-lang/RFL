from common413 import *
from actor413 import category,five,post
def score(pg,pc,w,cls):
 p=pg*(1-w)+pc*w;return np.array([np.mean(((cls>=3)-(p[3]+p[4]))**2),-np.log(p[cls]).mean()])
def evidence(f,cat,full):
 pg,pc=np.array(f)[:,:6]
 return post(pg,pc)[cat] if full else post(five(pg),five(pc))[max(0,cat-1)]
def run(out):
 sd={};groups=0;nr=Counter();base=['equal','external_terminal','external_process_also','own_terminal','own_process_also','conditional']
 for i in read(out/'start.json')['ids']:
  sums={a:np.zeros(2) for a in base};n=0
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   for k in 'UT':
    cases=read(dp/(k+'_cases.json'))
    for B in read(dp/(k+'_blocks.json')):
     t,j=B['target'];r=cases[t];cl=np.array([category(v['y'][str(j)]) for v in r['future']]);cls=np.maximum(cl-1,0);f=B['target_f'][0];pg,pc=[five(np.array(z)[:6]) for z in f];z=B['plan']['indices']['active'];eo=category(B['obs']['active']);ef=B['forecasts'][z]
     weights=dict(equal=.5,external_terminal=B['w']['active'],external_process_also=evidence(ef,eo,True),conditional=1.)
     for a,w in weights.items():sums[a]+=score(pg,pc,w,cls)
     for q,cc in enumerate(cl):
      other=np.delete(cls,q)
      for a,full in (('own_terminal',False),('own_process_also',True)):sums[a]+=score(pg,pc,evidence(f,cc,full),other)/8
     n+=1;nr['targets_with_any_goal_flip']+=bool(np.any(cls>=3));nr['targets_with_mixed_goal_flip']+=bool(np.any(cls>=3) and np.any(cls<3))
     nr['targets_with_any_terminal_change']+=bool(np.any(cls>0));nr['targets_with_observed_goal_flip_visits']+=int(np.sum(cls>=3))
  sd[str(i)]=dict(n=n,sums={a:v.tolist() for a,v in sums.items()});groups+=n
 tot={a:(np.sum([v['sums'][a] for v in sd.values()],0)/groups).tolist() for a in base}
 dump(out/'distance.json',dict(n_targets=groups,order=['goal_flip_brier','terminal_logloss'],scores=tot,by_source=sd,counts=nr))
if __name__=='__main__':run(P/sys.argv[1])

