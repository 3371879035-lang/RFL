"""Independent arithmetic on proposals & tape logs only; no actor, plant or learned policy imports."""
from audit525 import raw,read,ci
from verifyA import verify_episode
from verifyPost import confirm
from collections import Counter
import numpy as np

def check_programs(v,options,parent=()):
 # Reconstruct all publicly active intervals in order using only logged states.
 by_src={}
 for i,(s,x,u) in enumerate(zip(v['state'],v['request'],v['submitted'],strict=True)):
  by_src.setdefault(x,[]).append(([*s,i],u))
 it=iter(options)
 for x in sorted(by_src):
  z=by_src[x]
  for k in range(9):
   levels=sorted(set(s[k] for s,_ in z))
   for l in [-100]+levels:
    for h in levels+[100]:
     actions={u for s,u in z if l<=s[k]<=h}
     for b in range(4):
      if actions-{b}:assert next(it)==parent+((x,k,l,h,b),)
 assert next(it,None) is None

def dist(a):
 a=np.array(a)
 return dict(net=int(a.sum()),per_root=ci(a/32),wtl=[int((a>0).sum()),int((a==0).sum()),int((a<0).sum())])
def endcheck(tag,c,select7):
 cases=raw(tag+'.cover');grades=raw(tag+'.endgrade')
 tab=read('coverage.json')['table'];coef=np.load('active/post.npz')
 local={d['root']:d for d in c['details']}
 rows=[]
 for h,grade in zip(cases,grades,strict=True):
  o=h['o'];verify_episode(o,())
  if o['bit']!=0:assert not grade and 'chains' not in h;continue
  assert [t for t,_ in grade]==list(range(701,733))
  opts=h['first'][0];check_programs(o,opts)
  root=h['r'];z=dict(root=root)
  assert list(h['chains'])==list('rsd')
  for t,cache in grade:
   for q,v in cache.items():
    assert v['bit'] in (0,1,2,3)
    verify_episode(v,q)
  for k,b in h['chains'].items():
   a=b['a'];v=b['v'];f=b['final'];m=b['menu'];out=b['raw']
   n=verify_episode(v,a)
   assert len(b['first'])==len(opts) and opts[int(np.argmax(b['first']))]==a
   assert m[b['pick']]==f and m[0]==a and len(m)==len(set(m))<=16 and np.isfinite(out).all()
   if k=='d':
    mm,xx=b['views'][0]
    assert not mm[:,42:234].any() and not xx[:,83:].any()
   partial=v['bit'] in (1,2) and o['executed']!=v['executed']
   if partial:
    pool=b['pool'];check_programs(v,pool,a)
    ix,_=select7(v,pool,b['w'],tab[str(v['bit'])])
    assert b['ix']==ix and len(set(ix))==7
    assert m==[a,()]+[q for j in ix for q in (pool[j][1:],pool[j])]
    confirm(b,out,m,v['bit'],coef[k])
   else:
    assert 'pool' not in b
    values=np.where(out[:,2]>=out[0,2],out[:,9],-np.inf)
    values[0]=0
    assert int(values.argmax())==b['pick']
   wins=[];hit=[]
   for t,cache in grade:
    tr=[cache[q] for q in ((),a,f[1:],f)]
    O,A,B,F=[x['bit'] for x in tr]
    wins.append([int(O==3),int(A==3),int(F==3),int(A!=3 and F==3),int(A==3 and F!=3)])
    if partial and len(f)==2 and f[:1]==a and O==0 and A in (1,2) and B in (1,2) and F==3 and all(any(x!=y for x,y in zip(tr[i]['executed'],tr[j]['executed'])) for i,j in [(0,1),(0,2),(1,3),(2,3)]):
     hit.append(t)
   oy,ay,fy,good,bad=map(int,np.sum(wins,0))
   assert fy-ay==good-bad
   if k=='r':
    assert a==h['a'] and v==h['receipt'] and partial==(root in local)
    if partial:
     d=local[root];assert d['AO']==[ay,oy] and fy==d['wins'][1] and hit==d['hit_ids']
   z[k]=dict(bit=v['bit'],partial=partial,steps=n+len(o['request']),A=ay,O=oy,F=fy,rescue=good,harm=bad,hit=hit,
    choice='A' if f==a else 'O' if not f else 'AB' if f[:1]==a else 'other')
  for k in 'sd':z['same_'+k]=h['chains']['r']['a']==h['chains'][k]['a']
  rows.append(z)
 assert len(rows)==sum(h['o']['bit']==0 for h in cases)
 def total(k,subset):
  a=[x[k] for x in subset]
  return dict(n=len(a),initial=dict(Counter(b['bit'] for b in a)),partial=sum(b['partial'] for b in a),
    strict=sum(bool(b['hit']) for b in a),tapes=sum(len(b['hit']) for b in a),
    action=dict(Counter(b['choice'] for b in a)),**{u:sum(b[u] for b in a) for u in ('A','O','F','steps','rescue','harm')})
 arms={k:total(k,rows) for k in 'rsd'}
 pair={}
 for k in 'sd':
  d=np.array([x['r']['F']-x[k]['F'] for x in rows]);first=np.array([x['r']['A']-x[k]['A'] for x in rows])
  pair[k]=dict(**dist(d),first=dist(first),increment=dist(d-first),same_first=sum(x['same_'+k] for x in rows))
  assert pair[k]['net']==arms['r']['F']-arms[k]['F']
 strata={str(i):{k:total(k,[x for x in rows if x['r']['bit']==i]) for k in 'rsd'} for i in range(4)}
 return dict(roots=len(cases),n=len(rows),tapes=32*len(rows),arms=arms,pair=pair,by_r_first=strata,details=rows)
