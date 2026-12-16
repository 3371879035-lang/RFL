"""Post-stop descriptive decomposition using frozen data only, no new decisions."""
from audit523 import *
z=read('RESULTS.json')
assert z['decision']=='STOP_B'
chain('B')
g=raw('B.plan');d=raw('B.grade')
out={}
for name,ix in [('all',range(256)),('low',range(0,256,2)),('high',range(1,256,2))]:
 transitions=np.zeros((3,4,4),dtype=int)
 other=np.zeros((4,4),dtype=int)
 rr=[];win=[];block=np.zeros(8,int);loss=[]
 for i in ix:
  x=d[i][0];seen=set();delta=0
  for j,b in enumerate(g[i][0]['blocks']):
   er=b['log'][0][1]['bit']
   assert er==g[i][1]['blocks'][j]['log'][0][1]['bit']
   r,s=x[:2,j];matrix=other
   if er!=3:
    if er in seen:
     matrix=transitions[er]
     v=(s==er).sum()-(r==er).sum()
     delta+=v;block[j]+=v
    seen.add(er)
   np.add.at(matrix,(s,r),1)
  rr.append(delta);win.append(int((x[0]==3).sum()-(x[1]==3).sum()))
  f=z['B']['details'][i]
  assert f[1]['rec']-f[0]['rec']==delta
  loss.append(f[1]['failure']-f[0]['failure'])
 def tab(a,k):
  return dict(n=a.sum(),matrix=a,r_minus_s=a.sum(0)-a.sum(1),rec=[a[:,k].sum(),a[k,:].sum()] if k!=3 else None)
 out[name]=dict(repeat=[tab(v,k) for k,v in enumerate(transitions)],outside=tab(other,3),rec_by_block=block,
  fewer_rec=ci(rr),extra_win=ci(win),fewer_failure=ci(loss),
  wtl=[sum(np.sign(rr)==v) for v in [1,0,-1]],flow_breakdown=[[sum((np.sign(rr)==v)&(np.sign(win)==u)) for u in [1,0,-1]] for v in [1,0,-1]])
assert np.array(out['all']['repeat'][0]['rec']).size==2
post=z['T']['coverage']['post']['rows']
modes={}
for r in post:
 a=r['p'][0]>r['p'][1];b=r['delta']>0
 key='raw%d_cal%d'%(a,b)
 v=modes.setdefault(key,dict(n=0,gain=0,strict=0,tapes=0))
 v['n']+=1;v['gain']+=round(32*(r['obs'][0]-r['obs'][1]));v['strict']+=int(r['strict']>0);v['tapes']+=r['strict']
out['terminal']=modes
save('diagnosis.json',out)
for key in ['all','low','high']:
 u=out[key];print(key,u['wtl'],u['rec_by_block'],u['fewer_rec'],u['flow_breakdown'])
 for i,t in enumerate(u['repeat']+[u['outside']]):print(i,t['n'],t['rec'],t['r_minus_s'])
print(modes)
