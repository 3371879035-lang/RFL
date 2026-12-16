from audit502 import read,raw,chain,check
from collections import Counter
def replay(v,q):
 for j,(x,a,d) in enumerate(zip(v['state'],v['request'],v['executed'],strict=True)):
  req=next((k for src,l,lo,hi,k in reversed(q) if src==a and lo<=(*x,j)[l]<=hi),a)
  assert d==req
def verify(roots):
 hashes=chain('P');p=raw('P.plan');g=raw('P.grade');assert [r['r'] for r in p]==roots['ceiling']
 counts=Counter();rows=[]
 for h,t in zip(p,g,strict=True):
  o=h['o'];replay(o,())
  assert len(t)==32*int(o['bit']==0)
  counts['entry'+str(o['bit'])]+=1
  rep=h['repairs'];counts['first_trials']+=h['N'];counts['local_roots']+=int(bool(rep));counts['first_repairs']+=len(rep)
  assert len(set(a for a,_,_ in rep))==len(rep)
  families=set()
  for a,v,b in rep:
   replay(v,(a,));assert v['bit'] in (1,2) and v['executed']!=o['executed']
   counts['second_programs']+=len(b)
   if id(b) not in families:
    assert len(set(b))==len(b);families.add(id(b))
  summ=Counter()
  for f in t:
   hit=f['wins'];valid=f['a'];oo=f['o']
   assert all(s[0] in (1,2) and oo[0]==0 and s[1]!=oo[1] for s in valid.values())
   assert not hit or (f['possible'] and valid and f['examples'])
   assert all(k in valid and ids==sorted(set(ids)) and min(ids)>=0 and max(ids)<len(rep[k][2]) for k,ids in hit.items())
   if hit:
    i,j,vs=f['examples'];assert j in hit[i];a,_,b=rep[i];b=b[j]
    for v,u in zip(vs,((),(a,),(b,),(a,b))):replay(v,u)
    Y=[(v['bit'],bytes(v['executed'])) for v in vs]
    assert Y[:2]==[oo,valid[i]] and Y[2][0] in (1,2) and Y[3][0]==3
    for l,r in ((0,1),(0,2),(1,3),(2,3)):assert any(a!=b for a,b in zip(Y[l][1],Y[r][1]))
   summ.update(tapes=1,O0=int(oo[0]==0),replica=int(bool(valid)),physically_live=int(bool(valid) and f['possible']),any_AB=int(bool(f['sufficient'])),allB=int(bool(hit)),
    seven=int(any(min(ids)<7 for ids in hit.values())),firstB=int(any(0 in ids for ids in hit.values())),fixedA=int(0 in hit),fixed7=int(0 in hit and min(hit[0])<7),fixed1=int(0 in hit and 0 in hit[0]))
  rows.append(dict(r=h['r'],law=h['z'],N=h['N'],partial=len(rep),**summ))
 keys=['tapes','O0','replica','physically_live','any_AB','allB','seven','firstB','fixedA','fixed7','fixed1']
 detail={k:dict(roots=sum(r.get(k,0)>0 for r in rows),tapes=sum(r.get(k,0) for r in rows)) for k in keys}
 return dict(gates=dict(physical_support=detail['allB']['roots']>=8),counts=dict(counts),support=detail,hashes=hashes,rows=rows)
