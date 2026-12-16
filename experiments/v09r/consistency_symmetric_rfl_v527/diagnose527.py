"""Post-stop descriptive decompositions. Does not generate any new actions."""
from audit527 import *
import os
from collections import Counter
z=read('RESULTS.json');assert z['decision']=='STOP_PILOT'
os.chdir('pilot')
mem=raw('memory.plan');g=raw('memory.grade')
diff=[];v=[];e=[]
for h,y in zip(mem,g,strict=True):
 y1,y2=y['fifo'],y['adapt']
 assert np.array_equal(y1[1][1],y2[1][1]) and np.array_equal(y1[2][1,0],y2[2][1,0])
 diff.append([sum(t['loss'] for t in h[k]) for k in ('clear','fifo','adapt')])
 v.append([int((d==3).sum()) for d in (y1[1][1],y1[1][0],y2[1][0])])
 if h['old'] and all((a[0]==3).sum()>=4 and (a[1]==3).sum()<=2 for a in y1[0]):
  def active(k):
   b=h[k];t=b['log'][0][1]
   return int(b['plan']!=h['old'] and bool(t['hits']) and t['bit']!=3)
  a=[]
  for k,d in [('fifo',y1),('adapt',y2)]:
   b=h[k][0];t=b['log'][0][1]
   a.append([active(k+'_fork')-int(b['plan']!=h['old'] and bool(t['hits']) and t['bit']!=3),int((d[2][1,1]==3).sum())/16])
  e.append(np.subtract(a[1],a[0]))
def desc(x):
 x=np.asarray(x)
 return dict(effect=ci(x),total=x.sum(),wtl=[int((np.sign(x)==i).sum()) for i in [1,0,-1]])
a,b=np.array(diff),np.array(v);ee=np.array(e)
out=dict(withdraw=desc(ee[:,0]),third=desc(ee[:,1]),stable_loss=desc(a[:,1]-a[:,2]),stable_win=desc(b[:,2]-b[:,1]),stable_win_clear=desc(b[:,2]-b[:,0]))
del mem,g
chains=raw('chain.plan')
rows={v['root']:v for v in z['chain']['details']}
dis=[]
for h in chains:
 if 'chains' not in h or not h['chains']['r']['partial']:continue
 p=h['chains'];r=h['r'];v=rows[r]
 nom=p['nom_r']['final']!=p['nom_off']['final']
 pick=p['r']['final']!=p['off']['final']
 if nom or pick:dis.append(dict(root=r,nom=nom,pick=pick,delta=[p[k]['sel']['delta'] for k in ['off','r']],wins=[v[k]['F'] for k in ['off','r']]))
out['disagreements']=dis
del chains
plans=raw('stream.plan');grades=raw('stream.grade')
for k,name in [(0,'fifo'),(2,'clear'),(3,'strong'),(4,'strong_adapt')]:
 losses=[];wins=[];rec=[]
 for col,(y,laws) in zip(plans,grades):
  def loss(i):return sum(b['loss'] for b in col[i]['blocks'])
  def freq(i):
   seen=set();s=0
   for q,block in zip(y[i],col[i]['blocks']):
    b=block['log'][0][1]['bit']
    if b!=3:
     if b in seen:s+=int((q==b).sum())
     seen.add(b)
   return s
  losses.append(loss(k)-loss(1));wins.append(int((y[1]==3).sum()-(y[k]==3).sum()));rec.append(freq(k)-freq(1))
 out['vs_'+name]=dict(loss=desc(losses),wins=desc(wins),rec=desc(rec))
save('../diagnosis.json',out)
print('disagreements',dis)
for k,v in out.items():
 if k=='disagreements':continue
 for t,j in (v.items() if k.startswith('vs') else [(k,v)]):
  print(k,t,j['total'],[round(j['effect'][n],5) for n in ['mean','lo','hi']])
