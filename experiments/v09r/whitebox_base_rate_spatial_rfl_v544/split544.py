"""Exploratory split-tape ledger. No policy or environment imports."""
from audit544 import *
from collections import Counter,defaultdict

def training(path,arm):
 cells=Counter();support=Counter();paired=[]
 for f in sorted(path.glob('?'+arm+'?.data.npz')):
  rep,a,j=f.stem[:3]
  with np.load(f) as z:
   m=z['mask'][:,:,0]
   edge=m[:,:,None]&m[:,None,:]&np.triu(np.ones((8,8),bool),1)[None]
   def gaps(name):
    w=z[name].sum(-1).astype(int)
    return w[:,:,None]-w[:,None,:]
   d=gaps('discovery');c=gaps('confirmation')
   rec=z['extensions'];r,i=np.where(rec[:,:,0]>=0);a,b,left,right=rec[r,i].astype(int).T
   v=np.zeros_like(d)
   np.add.at(v,(r,a,b),1)
   fresh=np.zeros_like(d);np.add.at(fresh,(r,a,b),left-right)
   cells['calls']+=int(len(m)*248)
   cells['extension_trials']+=2*len(i)
   for tag,sel in [('initial',edge),('expanded',edge&(v>0)),('unexpanded',edge&(v==0))]:
    z1=d+fresh
    group=dict(n=sel,first_zero=sel&(d==0),later_detected=sel&(d==0)&(fresh!=0),
       discovery_zero=sel&(z1==0),conf_zero=sel&(c==0),same=sel&(z1*c>0),opposite=sel&(z1*c<0),
       hidden_positive=sel&(d==0)&(c!=0),hidden_aligned=sel&(d==0)&(fresh*c>0),hidden_reversed=sel&(d==0)&(fresh*c<0))
    for k,vv in group.items():cells[tag+'_'+k]+=int(vv.sum())
   if j=='0':continue
   labs=z['cls'][-224:];conf=z['confirmation'][-224:].astype(int);disc=z['discovery'][-224:].astype(int)
   screen={r['root']:r[arm] for r in gz(path/f'screen{rep}{j}.gz')}
   support['examined']+=len(screen)
   ab=defaultdict(dict)
   for ix,(r,s,l,Q,_) in enumerate(gz(path/f'extra{rep}{arm}{j}.gz')):
    assert labs[ix]==l and m[ix-224].sum()==len(Q)
    e=next(h for h in screen[r]['cases'] if h['env']==s)
    assert e['cls']==l
    if (s,l) in [(0,1),(1,2)]:ab[r][l]=(ix,e,Q)
   for r,w in ab.items():
    if len(w)<2:continue
    (u,h,X),(v,b,Y)=w[1],w[2]
    assert X[0]==Y[0] and h['receipt'][2]==b['receipt'][2]==0
    z0=np.array(b['screen']);g=z0-z0[0]
    assert len(z0)==len(Y)
    idx=max(range(1,len(Y)),key=lambda k:(min(g[k]),sum(g[k]),-k))
    assert min(g[idx])>0
    paired.append(dict(root=r,same_t=h['t']==b['t'],old=X[0],alt=Y[idx],screen=g[idx].tolist(),
     old_stable=int(conf[u,0].sum()),old_changed=int(conf[v,0].sum()),
     discovery=int((disc[v,idx]-disc[v,0]).sum()),confirmation=int((conf[v,idx]-conf[v,0]).sum())))
 visits=np.sum([u['pair_visits'] for u in read(path/'terminal.json') if u['arm']==arm],0)
 assert len({h['root'] for h in paired})==len(paired)
 support.update(pairs=len(paired),same_t=sum(q['same_t'] for q in paired))
 return dict(cells=cells,visits=visits.tolist(),support=support,
     checks={k:ci([u[k] for u in paired]) for k in ('old_stable','old_changed','discovery','confirmation')},pairs=paired)

def evaluation(path):
 data=defaultdict(lambda:defaultdict(list));raw=[]
 for row,y in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  if 'matched' not in row:continue
  strict=all(sum(u)>=4 and sum(v)<=2 for u,v in y['evidence'])
  a,b=[np.array(d).reshape(-1,2,8).sum(2) for d in y['matched_screen']]
  good=min(a[0])>=4 and max(b[0])<=2
  typ=('AB' if np.any((b[1:]>b[0]).all(1)) else 'AC') if good else 'other'
  x={'root':row['r'],'typ':typ,'strict':strict,'first':row['matched_t']==60000}
  measure={}
  for side,(q,_),out in zip(('stable','changed'),row['matched'],y['matched'],strict=True):
   old,new=map(np.array,out)
   for tag,v in [('switch',q!=row['old']),('gain',sum(new-old)),('rescue',sum(new>old)),('harm',sum(new<old)),('old',old.sum())]:
    measure[side+'_'+tag]=int(v)
  measure['both_improve']=int(measure['stable_gain']>=0 and measure['changed_gain']>0)
  measure['correct_switch_pair']=int(not measure['stable_switch'] and measure['changed_switch'])
  raw.append(dict(**x,**measure))
  for group in ['all',typ]+(['strict','strict_'+typ] if strict else []):
   for m in ['all','familiar' if row['r']%2 else 'held']:
    for key,v in measure.items():
     data[group+'_'+m][key].append(v)
     if x['first']:data[group+'_first_'+m][key].append(v)
 return dict(table={k:{t:ci(v) for t,v in g.items()} for k,g in data.items()},rows=raw)
if __name__=='__main__':
 out={}
 for name in ('dev','formal'):
  path=Path(name)
  if path.exists():out[name]=dict(train={a:training(path,a) for a in 'rsdx'},evaluation=evaluation(path))
 with open('split.json','x') as f:json.dump(out,f,indent=1,allow_nan=False)
