"""Pilot arithmetic audit. No plant, policy, torch or experiment runner imported."""
from stats528 import *
from verifyA import verify_episode
from verifyB import metrics
from verifyC import memory
from powerpilot import continuous
from collections import Counter
M=['00','10_unified','10_axis'];N=M+['clear','strong']
def mem():
 data=raw('memory.plan');grades=raw('memory.grade')
 assert len(data)==len(grades)==512 and [p['r'] for p in data]==roots['memory']
 allm={};base=None;arr=[]
 for k in M:
  pairs=[]
  for p,g in zip(data,grades):
   assert p[k+'_fork']['log'][0]==p['00_fork']['log'][0]
   assert all(np.array_equal(x,y) for x,y in zip(g[k][0],g['00'][0]))
   assert np.array_equal(g[k][1][1],g['00'][1][1])
   pairs.append((dict(**{a:p[a] for a in ('r','z','alt','src','old')},paths=[p[k],p['clear']],fork=p[k+'_fork']),g[k]))
  h=memory(pairs);rows=h.pop('details')
  def A(fn,invalid=False):return np.array([fn(j) for j in rows if j['bad'] or not invalid])
  v={'stable':A(lambda j:j['L'][1]['loss']-j['L'][0]['loss']),'dual':A(lambda j:j['L'][0]['win']-j['L'][1]['win']),
     'rate':A(lambda j:j['active'][1]-j['active'][0],True),'gain':A(lambda j:j['gain'][1]/16,True),'false':A(lambda j:j['active'][0],True)}
  if base is None:base=v
  h.update(vs00={m:ci(v[m]-base[m]) for m in v},stable=ci(v['stable']),net=v['stable'].sum(),power=continuous(ci(v['stable']),512,'memory','memory'))
  assert h['expired']['n']>=8 and h['expired']['n']==len(base['rate'])
  allm[k]=h;arr.append(v)
 return allm,{m:ci(arr[2][m]-arr[1][m]) for m in base}
def flow():
 p=raw('stream.plan');g=raw('stream.grade')
 assert len(p)==len(g)==512 and [q[0]['r'] for q in p]==roots['stream']
 logs=[]
 for group,(y,laws) in zip(p,g):
  assert y.shape==(5,8,16) and len(laws)==8 and len(group)==5 and y.min()>=0 and y.max()<=3
  assert [(a['method'],a['name']) for a in group]==[(k,'r') for k in N[:-1]]+[('00','s')]
  assert all(a['r']==group[0]['r'] and a['ab']=='full' and [b['log'][0] for b in a['blocks']]==[b['log'][0] for b in group[0]['blocks']] for a in group)
  assert all(a['blocks'][0]==group[0]['blocks'][0] for a in group[1:4])
  flag=np.r_[0,1+(np.diff(laws)!=0)]
  cols=[]
  for z,Y in zip(group,y):
   bs=[];cnt=0
   for b in z['blocks']:
    assert not any(f for q,v,f in b['log']) and b['plan']==b['log'][-1][0]
    n=sum(v['bit'] is not None for q,v,f in b['log']);cnt+=n
    assert b['nmem']==(n if z['method']=='clear' else cnt)
    bs.append(dict(b,nmem=cnt))
   vals=metrics(dict(z,blocks=bs),Y)
   assert vals['steps']==0
   block=[];seen=set()
   for b,w in zip(bs,Y):
    v=b['log'][0][1]['bit']
    block.append([b['loss'],int((w==3).sum()),int((w==v).sum()) if v!=3 and v in seen else 0])
    seen.add(v)
   for code,label in enumerate(('initial','same','changed')):
    mask=flag==code
    vals[label+'_n']=mask.sum()
    for j,metric in enumerate(('failure','win','rec')):vals[label+'_'+metric]=np.array(block)[mask,j].sum()
   for m in ['failure','win','rec']:assert sum(vals[l+'_'+m] for l in ('initial','same','changed'))==vals[m]
   cols.append(vals)
  logs.append(cols)
 keys=logs[0][0].keys()
 arr={m:np.array([[u[m] for u in line] for line in logs]).T for m in keys}
 totals={k:{m:arr[m][i].sum() for m in keys} for i,k in enumerate(N)}
 signs={m:(1 if m.endswith('win') else -1) for m in keys}
 delta={}
 for i,k in enumerate(M):
  delta[k]={}
  for j in [0,1,3,4]:
   delta[k][N[j]]={m:dict(ci=ci(x),net=x.sum(),layer225=x[::2].sum(),layer400=x[1::2].sum()) for m,a in arr.items() if not m.endswith('_n') for x in [signs[m]*(a[i]-a[j])]}
 return totals,delta,{m:ci(signs[m]*(a[2]-a[1])) for m,a in arr.items() if not m.endswith('_n')}
def decide_pilot(h,d):
 gates={}
 e=h['00']['expired']
 for k in M[1:]:
  f=h[k]['expired'];x=d[k]['00']
  gates[k]=dict(withdraw=f['rate']['mean']>e['rate']['mean'] and f['rate']['mean']>=.50,
   recovery=f['gain'][1]['mean']>e['gain'][1]['mean'] and f['gain'][1]['mean']>=.10,
   stable_false=f['active'][0]<=e['active'][0],stable_gain=h[k]['stable']['mean']>=.07,
   power=(h[k]['power']['needed'] or 10**12)<=3500,dual=x['win']['net']>=0,
   changed=x['changed_failure']['net']>=0,continuation=x['same_failure']['ci']['hi']>=0,
   total=x['failure']['net']>=-5,recurrence=x['rec']['net']>=-5)
 return gates,next((k for k in M[1:] if all(gates[k].values())),None)

roots=read('pilot_roots.json')
if __name__=='__main__':
 check('pilot.lock')
 op=read('pilot.open')
 assert check('pilot.seal')<=op['time']<check('pilot.finish') and sha('pilot.seal')==op['seal']
 h,v=mem();t,d,z=flow()
 gates,_=decide_pilot(h,d)
 choice=all(gates['10_axis'].values())
 save('memory.json',dict(axis=choice,gates=gates,stable=h,flow=t,delta=d,axisVsUnified=[v,z]))
 print('MEM',choice,gates)
