"""Post-stop support check. Observation only: consumes no fresh roots, trials or grades."""
from audit537 import *
from collections import Counter,defaultdict
out=Path('dev');train=defaultdict(Counter);mem=defaultdict(Counter)
for f in sorted(out.glob('practice*.jsonl')):
 r,k=f.stem[-2:]
 with f.open() as g:
  records=[json.loads(l) for l in g if json.loads(l)[1]=='r']
 with np.load(out/(r+'r'+k+'.data.npz')) as z:
  Y=z['y']; mask=z['mask'][:,:,0];h=z['h'];l=z['mask'][:,0].sum(1)
 for j,(root,arm,blocks) in enumerate(records):
  for i,b in enumerate((0,2)):
   ii=j*2+i;s,q,log,Q,final=blocks[b]
   pos=1 if j%2==i else 2
   assert Q[0]==log[pos-1][0] and abs(h[ii,0,l[ii]-1,29]*256-log[pos-1][1])<1e-5
   y=Y[ii,1:len(Q),13:].reshape(-1,3,3)
   d,c,u=[int(x) for x in y.sum((0,1))]
   keys=['all','block'+str(b)+'_receipt'+str(pos)]
   if b==2 and pos==1:
    sw=s!=blocks[1][0];same=Q[0]==blocks[1][1]
    keys+=['first2_'+('switch' if sw else 'stable')+'_'+('same' if same else 'different')]
   for key in keys:train[key].update(menus=1,edited_A=Q[0][6]>=0,candidates=len(y),D=d,C=c,U=u)
for a,y in zip(gz(out/'commit1.gz'),gz(out/'grade1.gz'),strict=True):
 q,tr,Q,_,trip=a['changed'];A=a['old']
 ok,bad=zip(*[(sum(i)>=4,sum(j)<=2) for i,j in y['evidence']])
 valid=all(ok) and all(bad)
 u,v=np.array(y['old'])[:,2],np.array(y['changed'])[:,2]
 labels=['all','expired' if valid else 'other',f'was_stable_{int(all(ok))}_now_low_{int(all(bad))}']
 if valid:
  labels+=['expired_'+('edited' if A[6]>=0 else 'base'),'expired_'+('held' if a['r']%2==0 else 'familiar')]
 for k in labels:
  mem[k].update(n=1,moved=int(q!=A),old=int(sum(u)),new=int(sum(v)),both_zero=int(not (sum(u)+sum(v))),D=sum(y['D']),C=int(sum(v!=u)),rescue=int(sum(v>u)),harm=int(sum(v<u)),gain=int(sum(v)-sum(u)))
with open('support.json','x') as f:json.dump([train,mem],f,indent=2)
