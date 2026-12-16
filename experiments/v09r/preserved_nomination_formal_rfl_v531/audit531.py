"""Frozen pilot audit. Numerical records only. No environment, model or policy imports."""
from stats528 import *
from verifyB import metrics
from verifyC import memory
from powerpilot import continuous
from diagstats import analyze
from independent531 import chains
from scipy.stats import t
import gc

A=['r0','r1','s0','s1','d0','d1','r_clear']
def check_seals(tag):
 a=check(tag+'.lock');b=check(tag+'.seal');c=check(tag+'.finish')
 o=read(tag+'.open')
 assert a<=b<=o['time']<=c and o['seal']==sha(tag+'.seal')
 return {k:sha(tag+'.'+k) for k in ('lock','seal','open','finish')}

def contrast(x,m=1):
 x=np.array(x,dtype=float)
 return dict(sum=int(x.sum()),ci=ci(x,m),low=int(x[::2].sum()),high=int(x[1::2].sum()),wtl=[int((np.sign(x)==j).sum()) for j in (1,0,-1)])

def stream_report():
 plans=raw('stream.plan');sc=raw('stream.grade')
 assert len(plans)==len(sc)==512
 stats=[];diff={};ints=[]
 for idx,(group,(Y,laws)) in enumerate(zip(plans,sc)):
  assert Y.shape==(7,8,16) and Y.min()>=0 and Y.max()<=3
  assert len(group)==7 and len(laws)==8
  assert [(z['name'],z['method']) for z in group]==[(a,b) for a in 'rsd' for b in ('base','new')]+[('r','clear')]
  entries=np.array([b['log'][0][1]['bit'] for b in group[0]['blocks']])
  repeated=np.array([e!=3 and e in entries[:j] for j,e in enumerate(entries)])
  strata=np.where(repeated,entries,3)
  flags=np.r_[0,1+(np.diff(laws)!=0)]
  nums=[]
  for z,x in zip(group,Y):
   assert z['r']==15700200000000000+idx
   bs=[];cnt=0
   for b,ref in zip(z['blocks'],group[0]['blocks'],strict=True):
    assert b['log'][0]==ref['log'][0] and b['plan']==b['log'][-1][0]
    assert not any(c for q,v,c in b['log']) and all(len(q)<=2 for q,v,c in b['log'])
    n=sum(v['bit'] is not None for q,v,c in b['log']);cnt+=n
    assert b['nmem']==(n if z['method']=='clear' else cnt)
    bs.append(dict(b,nmem=cnt))
   h=metrics(dict(z,blocks=bs),x)
   assert h['steps']==0 and h['trialfail']==0
   assert h['opp']==16*repeated.sum()
   blocks=np.array([[b['loss'],int((w==3).sum()),int((w==e).sum())*int(flag)] for b,w,e,flag in zip(bs,x,entries,repeated)])
   assert all(blocks[:,j].sum()==h[k] for j,k in enumerate(['failure','win','rec']))
   for i,lab in enumerate(['initial','same','switch']):
    h[lab+'_n']=int((flags==i).sum())
    for j,k in enumerate(['failure','win','rec']): h[lab+'_'+k]=int(blocks[flags==i,j].sum())
   for mask,lab in [(repeated,'rep'),(strata==2,'two'),(np.ones(8,dtype=bool),'all')]:
    u=x[mask].flatten()
    for code,n in enumerate(np.bincount(u,minlength=4)):h[f'{lab}_{code}']=int(n)
    h[lab+'_late']=int(((u&1)==0).sum());h[lab+'_damage']=int(((u&2)==0).sum())
   nums.append(h)
  stats.append(nums)
  for i,j in [(1,3),(0,2),(1,0),(3,2),(5,4),(1,6),(1,2),(1,5)]:
   M=np.zeros((4,4,4),int)
   for h in range(8):np.add.at(M[strata[h]],(Y[j,h],Y[i,h]),1)
   diff.setdefault((i,j),[]).append(M)
  for a in range(3):
   for j in range(8):
    l,r=[z['blocks'][j]['log'] for z in group[2*a:2*a+2]]
    if l==r:continue
    k=next(n for n,(aa,bb) in enumerate(zip(l,r)) if aa!=bb)
    if all(group[2*a]['blocks'][b]==group[2*a+1]['blocks'][b] for b in range(j)):
     q,v,_=l[k-1];assert k>0 and ((v['bit']==1 and len(q) in (0,2)) or (v['bit'] in (1,2) and len(q)==1)) and l[k][0]!=r[k][0]
     ints.append([a,idx,j,len(q),int(l[k][1]['bit']==3),int(r[k][1]['bit']==3)])
 arr={k:np.array([[v[k] for v in row] for row in stats],int).T for k in stats[0][0]}
 totals={key:{k:int(x[h].sum()) for k,x in arr.items()} for h,key in enumerate(A)}
 out={}
 for (i,j),rows in diff.items():
  m=np.array(rows)
  z=m.sum(2)-m.sum(3)
  assert np.array_equal(z[:,:3].sum(1),np.array([arr['rep_'+str(k)][i]-arr['rep_'+str(k)][j] for k in range(4)]).T)
  codes=np.diagonal(z[:,:3,:3],axis1=1,axis2=2)
  assert np.array_equal(codes.sum(1),arr['rec'][i]-arr['rec'][j])
  item={k:contrast((x[i]-x[j])*(1 if k.endswith('win') else -1),4 if k in ('win','early','time','failure') else 1) for k,x in arr.items() if k not in ('episodes','opp') and not k.endswith('_n')}
  out[A[i]+'-'+A[j]]=dict(benefit=item,rec_delta_by_code=codes.sum(0),matrix=m.sum(0))
 return dict(totals=totals,comparisons=out,first_divergences=ints)

def mem_report():
 p=raw('memory.plan');g=raw('memory.grade');assert len(p)==len(g)==512
 summary={};rows={}
 for n,(a,b) in enumerate(zip(p,g)):
  assert len(a)==len(b)==6 and all(q['r']==15700100000000000+n for q in a)
  assert [(q['arm'],q['mode']) for q in a]==[(i,k) for i in 'rsd' for k in ['base','new']]
  for i in [0,2,4]:
   assert a[i]['src']==a[i+1]['src'] and a[i]['old']==a[i+1]['old']
   assert all(np.array_equal(x,y) for x,y in zip(b[i][0],b[i+1][0]))
   for h in range(2):
    for j in range(5):
     assert a[i]['paths'][h][j]['log'][0]==a[i+1]['paths'][h][j]['log'][0]
 for i,k in enumerate(A[:6]):
  h=memory([(x[i],y[i]) for x,y in zip(p,g)])
  details=h.pop('details')
  v=np.array([[d['L'][1]['loss']-d['L'][0]['loss'],d['L'][0]['win']-d['L'][1]['win'],d['active'][1]-d['active'][0],d['gain'][1]/16,d['bad']] for d in details])
  h['stable']=ci(v[:,0]);h['power']=continuous(h['stable'],512,'memory','memory')
  h['stable_dual']=ci(v[:,1]);summary[k]=h;rows[k]=v
  if i%2:
   base=rows[A[i-1]];assert np.array_equal(base[:,4],v[:,4])
   h['delta']={name:ci((v-base)[v[:,4]==1 if j>=2 else slice(None),j]) for j,name in enumerate(('stable','dual','withdraw','gain'))}
 return summary
def decide(flow,mem):
 r=mem['r1'];exp=r['expired'];f=flow['comparisons'];cmp=f['r1-s1']['benefit'];base=f['r1-r0']['benefit']
 gs={k:bool(cmp[k]['ci']['lo']>0) for k in ('failure','early','win','time')}
 gs.update({k:bool(cmp[k]['sum']>=0) for k in ('rec','rep_0','rep_damage','rep_late')})
 gs.update({'vsBase_'+k:bool(base[k]['sum']>=0) for k in ('rep_0','rep_damage')})
 gs.update(power=(r['power']['needed'] or 10**12)<=3500,withdraw=bool(exp['n']>=8 and exp['rate']['mean']>=.50),recovery=bool(exp['n']>=8 and exp['gain'][1]['mean']>=.10))
 return gs
if __name__=='__main__':
 assert 'core530' not in sys.modules and 'plant530' not in sys.modules and 'torch' not in sys.modules
 before=read('before530.json');old=Path('../code2_resolve_formal_rfl_v530')
 assert len(before)==715 and {p.relative_to(old).as_posix():sha(p) for p in old.rglob('*') if p.is_file()}==before
 assert all(sha(f)==before['dev/'+f]==h for f,h in read('fixture.json').items())
 for a in 'rsd':
  for i in range(1,4):
   with np.load(f'rep{i}/{a}.npz') as w:assert sum(w[k].size for k in w.files if k not in ('temp','private'))==240496
 assert read('pilot_roots.json')=={k:list(range(a,a+(2048 if k=='chain' else 512))) for k,a in [('memory',15700100000000000),('stream',15700200000000000),('chain',15700300000000000)]}
 hashes={'pilot':check_seals('pilot')};check('diag.lock');check('diag.finish')
 save('diag.json',analyze())
 flow=stream_report();gc.collect()
 mem=mem_report();gates=decide(flow,mem);ch,cg=chains();gates.update(cg)
 decision='ADVANCE' if all(gates.values()) else 'STOP_PILOT'
 result=dict(audit='VERIFIED',decision=decision,hashes=hashes,gates=gates,stream=flow,memory=mem,chain=ch)
 save('RESULTS.json' if decision=='STOP_PILOT' else 'pilot.json',result)
 print('VERIFIED',decision,sha('RESULTS.json' if decision=='STOP_PILOT' else 'pilot.json'))
 print(gates)
