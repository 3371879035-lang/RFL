"""Pilot arithmetic audit. No plant, policy, torch or experiment runner imported."""
from stats528 import *
from verifyA import verify_episode
from verifyB import metrics
from verifyC import memory
from powerpilot import continuous
from collections import Counter
M=['00','10','01','11'];N=M+['clear','strong']
def contrast(x):
 a,b,c,d=map(np.asarray,x)
 return {k:ci(u) for k,u in zip(['attention','statistics','interaction'],[(b-a+d-c)/2,(c-a+d-b)/2,d-b-c+a])}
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
 return allm,{m:contrast([v[m] for v in arr]) for m in base}
def flow():
 p=raw('stream.plan');g=raw('stream.grade')
 assert len(p)==len(g)==512 and [q[0]['r'] for q in p]==roots['stream']
 logs=[]
 for group,(y,laws) in zip(p,g):
  assert y.shape==(6,8,16) and len(laws)==8 and len(group)==6 and y.min()>=0 and y.max()<=3
  assert [(a['method'],a['name']) for a in group]==[(k,'r') for k in N[:-1]]+[('00','s')]
  assert all(a['r']==group[0]['r'] and a['ab']=='full' and [b['log'][0] for b in a['blocks']]==[b['log'][0] for b in group[0]['blocks']] for a in group)
  assert all(a['blocks'][0]==group[0]['blocks'][0] for a in group[1:5])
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
  for j in [0,4,5]:
   delta[k][N[j]]={m:dict(ci=ci(x),net=x.sum(),layer225=x[::2].sum(),layer400=x[1::2].sum()) for m,a in arr.items() if not m.endswith('_n') for x in [signs[m]*(a[i]-a[j])]}
 return totals,delta,{m:contrast(signs[m]*a[:4]) for m,a in arr.items() if not m.endswith('_n')}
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
def chains():
 p=raw('chain.plan');g=raw('chain.grade');keys=['rr','rs','sr','ss','dd']
 assert len(p)==len(g)==2048 and [q['r'] for q in p]==roots['chain']
 coeff=np.load('active/post.npz')
 rows=[]
 for h,y in zip(p,g):
  verify_episode(h['o'],())
  if h['o']['bit']!=0:
   assert not y
   continue
  assert [t for t,_ in y]==list(range(701,733))
  qs=h['pools'];first=h['first'];z=h['chains']
  assert set(z)==set(keys)
  for k in 'rsd':
   assert len(qs[k])==len(set(qs[k]))==len(first[k])
  rA=z['rr']['a'];sA=z['ss']['a']
  def rank(k,q):
   if q not in qs[k]:return None
   return int(np.count_nonzero(first[k]>first[k][qs[k].index(q)]))+1
  def gap(k,q):return float(first[k].max()-first[k][qs[k].index(q)]) if q in qs[k] else None
  row=dict(root=h['r'],same_pool=set(qs['r'])==set(qs['s']),same_order=qs['r']==qs['s'],same_A=rA==sA,
    rA=rA,sA=sA,r_rank_s=rank('r',sA),s_rank_r=rank('s',rA),r_gap=gap('r',sA),s_gap=gap('s',rA),
    r_broad=rA[0][2:4]==(-100,100),s_broad=sA[0][2:4]==(-100,100),same_move=rA[0][::4]==sA[0][::4])
  for k in keys:
   plan=z[k];a=plan['a'];f=plan['final'];v=plan['v'];Q=plan['menu'];out=plan['out']
   assert qs[k[0]][first[k[0]].argmax()]==a
   assert v==z[k[0]*2]['v']
   verify_episode(v,a)
   part=v['bit'] in (1,2) and v['executed']!=h['o']['executed']
   assert plan['partial']==part and Q[0]==a and f in Q
   if part:
    assert len(Q)==16
    sel=plan['sel'];W=coeff[k[1]]
    sig=1/(1+np.exp(-np.clip(out.astype(float),-30,30)))
    net=sig[:,5]-sig[:,6];net[0]=0
    j,l=map(int,(1+np.argsort(-net[1:],kind='stable'))[:2]);assert j==sel['j']
    axis=int(v['bit']==1);o=int(len(Q[j])==0);ab=int(len(Q[j])==2);b=1-o-ab
    x=np.r_[sig[j,5:9],net[j]-net[l],sig[j,2]-sig[0,2],sig[0,2],sig[j,2],sig[j,:2],sig[0,:2],axis,o,ab,(j//2)/7,net[1:].std(),sig[j,7 if axis else 8]]
    assert np.allclose(x,sel['features'])
    if W.shape[1]==26:x=np.r_[x,b,ab*x[2:4],b*x[2:4],o*x[2:4]]
    assert np.isclose((W@np.r_[1,x]).mean(),sel['delta'])
    assert Q[j if sel['delta']>0 else 0]==f
   else:
    pred=np.where(out[:,2]>=out[0,2],out[:,9],-np.inf);pred[0]=0
    assert Q[pred.argmax()]==f
   hits=[];wins=[]
   for t,cache in y:
    acts=[cache[q] for q in ((),a,f[1:],f)]
    O,A,B,F=[v0['bit'] for v0 in acts]
    wins.append([A==3,F==3,A!=3 and F==3,A==3 and F!=3])
    if part and len(f)==2 and f[:1]==a and O==0 and A in (1,2) and B in (1,2) and F==3 and all(any(x!=y0 for x,y0 in zip(acts[i]['executed'],acts[j]['executed'])) for i,j in [(0,1),(0,2),(1,3),(2,3)]):hits.append(t)
   a1,f1,res,harm=map(int,np.sum(wins,0));assert f1-a1==res-harm
   row[k]=dict(part=part,A=a1,F=f1,rescue=res,harm=harm,strict=hits,bit=v['bit'])
  for t,cache in y:
   for q,v in cache.items():verify_episode(v,q)
  if rA==sA:assert row['rr']==row['sr'] and row['rs']==row['ss']
  rows.append(row)
 save('chain_rows.json',rows)
 def panel(R):
  def arr(k,m='F'):return np.array([r[k][m] for r in R])
  def eff(x):return dict(net=x.sum(),ci=ci(x/32) if len(x)>1 else None)
  cells={}
  for k in keys:
   cells[k]=dict(**{m:arr(k,m).sum() for m in ('A','F','rescue','harm','part')},
    roots=sum(bool(r[k]['strict']) for r in R),tapes=sum(len(r[k]['strict']) for r in R),
    hold=eff(arr(k)-arr(k,'A')),first_code=Counter(int(r[k]['bit']) for r in R))
  a,b,c,d=[arr(k) for k in keys[:4]]
  return dict(n=len(R),cells=cells,effects={k:eff(v) for k,v in dict(first=arr('rr','A')-arr('ss','A'),end=a-d,vs_summary=a-arr('dd'),second_net=a-d-arr('rr','A')+arr('ss','A'),first_given_r=a-c,first_given_s=b-d,second_given_r=a-b,second_given_s=c-d,first_main=(a+b-c-d)/2,second_main=(a+c-b-d)/2,interaction=a-b-c+d).items()})
 changed=[r for r in rows if not r['same_A']]
 rank={k:np.percentile([r[k] for r in changed if r[k]!=None],[25,50,75]) for k in ['r_rank_s','s_rank_r','r_gap','s_gap']}
 groups={}
 for name,test in [('same_move',lambda r:r['same_move']),('new_move',lambda r:not r['same_move']),('rBroad',lambda r:r['r_broad'] and not r['s_broad']),('sBroad',lambda r:not r['r_broad'] and r['s_broad']),('bothLocal',lambda r:not r['r_broad'] and not r['s_broad']),('bothBroad',lambda r:r['r_broad'] and r['s_broad'])]:
  groups[name]=panel([r for r in changed if test(r)])
 return dict(all=panel(rows),changed=panel(changed),local=panel([r for r in rows if r['rr']['part']]),same_pool=sum(r['same_pool'] for r in rows),same_order=sum(r['same_order'] for r in rows),r_ties=sum(r['r_gap']==0 for r in changed),s_ties=sum(r['s_gap']==0 for r in changed),rank=rank,groups=groups)
def history_check():
 d=Path('../consistency_symmetric_rfl_v527')
 before=read('before527.json')
 now={p.relative_to(d).as_posix():sha(p) for p in d.rglob('*') if p.is_file()}
 assert before==now and len(now)==401
 return dict(n=len(now),manifest=now['SHA256SUMS.txt'],map_sha=sha('before527.json'),changed=0)
def sealcheck(k):
 t=check(k+'.lock');s=check(k+'.seal');op=read(k+'.open')
 assert t<=s<=op['time']<check(k+'.finish') and op['seal']==sha(k+'.seal')
 return sha(k+'.seal')
if __name__=='__main__':
 assert not any(x in sys.modules for x in ['torch','core527','plant527','arena463'])
 seals={k:sealcheck(k) for k in ['g','pilot']}
 check('audit.lock')
 roots=read('pilot_roots.json')
 R=sum(roots.values(),[])
 assert len(set(R))==len(R)==3360 and min(R)==14500000000000000 and max(R)<14510000000000000
 assert [r['r'] for r in raw('S.pool')]==roots['scope'] and [r['r'] for r in raw('fit0.pkl')]==roots['gradient']
 assert len(read('gradient.json')['records'])==9
 assert all(sha(k)==h for k,h in read('fixture.json').items())
 for i in range(1,4):
  for arm in 'rsd':
   with np.load(f'rep{i}/{arm}.npz') as v:assert sum(v[a].size for a in v if a.endswith(('weight','bias')))==240496
 chain_result=chains()
 hist,fx=mem()
 totals,d,stream_fx=flow()
 gates,winner=decide_pilot(hist,d)
 verdict='PILOT_APPROVED' if winner else 'STOP_PILOT'
 prior=history_check()
 if not winner:assert not any(Path(f).exists() for f in ['formal','gateE.json','power.json','training.done'])
 result=dict(version=528,status=verdict,winner=winner,gates=gates,history=prior,seals=seals,roots=len(R),memory=hist,stream=totals,paired=d,factorial=dict(memory=fx,stream=stream_fx),chain=chain_result,gradient=sha('gradient.json'))
 out='pilot_results.json' if winner else 'RESULTS.json'
 save(out,result)
 print('VERIFIED',verdict,winner,sha(out))
