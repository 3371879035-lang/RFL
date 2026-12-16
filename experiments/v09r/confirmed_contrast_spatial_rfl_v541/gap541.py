"""After-stop audit of evidence availability; no fitted policy nor fresh trials."""
from audit541 import *
from collections import Counter,defaultdict

def train():
 groups=defaultdict(Counter)
 for f in sorted(Path('dev').glob('?r?.data.npz')):
  z=np.load(f)
  for label,x,d,c,m in zip(z['cls'],z['x'],z['discovery'].astype(int),z['confirmation'].astype(int),z['mask'][:,:,0]):
   n=int(m.sum());g=groups['bABC'[label]];i,j=np.triu_indices(n,1)
   screen=d.sum(1)[i]-d.sum(1)[j];response=c.sum(1)[i]-c.sum(1)[j]
   emphasis=abs(screen)>=2
   g.update(n=1,nonempty_emphasis=int(emphasis.any()),pairs=len(i),focused=int(emphasis.sum()),conf_nonzero=int((response!=0).sum()),focused_conf_nonzero=int((emphasis&(response!=0)).sum()),reversed=int(((screen*response<0)&emphasis).sum()))
 return groups

def measure(path):
 groups=defaultdict(Counter);ledger=[]
 for a,y in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  if not all(sum(u)>=4 and sum(v)<=2 for u,v in y['evidence']):continue
  _,_,Q,_,p=a['changed'];cand=y['options'];g=a['changed_nom']
  disc=np.array([sum(t['discover']) for t in cand]);conf=np.array([sum(t['confirm']) for t in cand]);screen=np.array([sum(t['screen'][:6]) for t in cand])
  j=int(disc.argmax());i=Q.index(a['changed'][0])
  rank=sorted(range(1,len(p)),key=lambda k:-p[k][0]*p[k][1]*(2*p[k][2]-1))
  assert g==rank[0]
  old=a['old'];hist=[z for z in a['warm'] if z[2] is not None and z[0]==old]
  verified=sum(z[2][2] for z in hist)
  gap=int(conf[j]-conf[g])
  obs=dict(n=1,seen=int(bool(hist)),seen4=int(len(hist)>=4),wins3=int(verified>=3),
       lost=gap,disc=int(conf[j]-conf[0]),model=int(conf[g]-conf[0]),final=int(conf[i]-conf[0]),
       top2=int(j in rank[:2]),top3=int(j in rank[:3]),top_changed=int(i!=0),
       emphasis=int(abs(screen[j]-screen[g])>=2),identical=int(screen[j]==screen[g]),
       better=int(gap>0),tie=int(gap==0),worse=int(gap<0))
  keys=['all','not_seen' if not hist else 'seen']
  if j and j!=g:
   keys+=['contested','same_base' if Q[j][:4]==old[:4] else 'rebuild','contested_seen' if hist else 'contested_unseen','contested_emphasis' if obs['emphasis'] else 'contested_rest','rank_'+str(rank.index(j)+1)]
  for k in keys:groups[k].update(obs)
  ledger.append(dict(root=a['r'],previous=len(hist),old_wins=verified,discovery=j,nom=g,chosen=i,rank=rank,screen6=screen.tolist(),confirm=conf.tolist(),**obs))
 return dict(groups=groups,ledger=ledger)
out=dict(training=train(),dev=measure(Path('dev')))
with open('gap.json','x') as f:json.dump(out,f,indent=1)
