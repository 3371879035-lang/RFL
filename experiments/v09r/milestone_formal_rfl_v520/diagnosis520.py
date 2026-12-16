"""Exploratory only, post-stop; no model/plant imports or new interactions."""
from audit520 import *
from collections import Counter,defaultdict
assert read('RESULTS.json')['decision']=='STOP_T'
t=read('gateT.json')['report'];c=t['coverage']
def stats(x):
 x=np.asarray(x)
 return dict(n=len(x),net=x.sum(0),wtl=[(x>0).sum(0),(x==0).sum(0),(x<0).sum(0)])
f=raw('T.plan')
def loss(q):return sum(b['loss'] for b in q['blocks'])
flow=stats([loss(s)-loss(r) for r,s in f])
gen=defaultdict(list)
for row,g in zip(raw('T.transfer'),raw('T.grade'),strict=True):
 p=row['pred'];f=row['f'];y=g[0][:,f,2].astype(int)
 for k in ['Summary','Mismatch','StrongFull','Pre']:
  if k not in p:continue
  a,b,u=[p[h][f,2] for h in ('Full',k,'Pre')]
  i,j,l=[int(z.argmax()) for z in (a,b,u)]
  if i==j:continue
  v=y[:,i]-y[:,j];cat='Full_only' if l==j else 'control_only' if i==l else 'both'
  for z in ['all',cat]:
   gen[k+'/'+z].append([v.sum(),(v>0).sum(),(v<0).sum(),v[:12].sum(),v[12:].sum(),24*(a[i]-a[j]),24*(b[i]-b[j])])
gen={k:stats(x) for k,x in gen.items()}
data=defaultdict(list);mode=Counter()
for h,z in zip([h for h in raw('T.cover') if h['o']['bit']==0],c['end2end']['details'],strict=True):
 assert h['r']==z['root']
 r,s,d=[h['chains'][a]['a'][0] for a in 'rsd']
 def tag(a):return 'broad' if a[2:4]==(-100,100) else 'x'+str(a[1])
 def name(a):return tag(a)+':'+str(a[0])+'->'+str(a[-1])
 for i,a in zip('rsd',(r,s,d)):mode[i+' '+name(a)]+=1
 for k,a in zip('sd',(s,d)):
  v=[z['r'][key]-z[k][key] for key in ('A','F')]
  x='identical' if r==a else 'different_action' if (r[0],r[-1])!=(a[0],a[-1]) else 'same_action'
  for typ in [x,'entry'+str(z['r']['bit']),name(r)+' vs '+name(a),tag(r)+' vs '+tag(a),'all']:
   data[k+'/'+typ].append(v)
first={k:stats(v) for k,v in data.items()}
post=c['post']['rows']
raw_net=[int(round((r['obs'][0]-r['obs'][1])*32)) if r['p'][0]>r['p'][1] else 0 for r in post]
dec_net=[int(round((r['obs'][0]-r['obs'][1])*32)) if r['delta']>0 else 0 for r in post]
assert sum(dec_net)==c['anchored']['gain']
print('flow',flow,'raw',sum(raw_net),'cal gain',ci((np.array(dec_net)-raw_net)/32))
print('arms',mode.most_common(15))
for k,v in sorted(first.items(),key=lambda item:item[1]['net'][0]):
 if k.startswith('s/') and v['n']>=8:print(k,v['n'],v['net'])
for k,v in gen.items():
 if 'Summary' in k or k.endswith('all'):print(k,v['n'],v['net'],v['wtl'][0][0],v['wtl'][1][0],v['wtl'][2][0])
save('diagnosis.json',dict(flow=flow,gen_columns='net,rescue,harm,first12,last12,expected_by_full,expected_by_control',gen=gen,first_columns='A,final',first=first,arm_actions=mode,raw_net=sum(raw_net),cal_change=ci((np.array(dec_net)-raw_net)/32)))
