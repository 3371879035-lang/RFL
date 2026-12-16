"""Third-ticket base/ref are shared actual cached objects; observer-only counterfactuals execute after all locks."""
from shared415 import *
from raw414 import reconstruct,uc
def observe_verify(R,k,r,extra,programs,last):
 base_ids=r['third']['ids'][:2];assert extra['ids'][:2]==base_ids
 h=r['h'];g=r['g'];b,ib=R[k,base_ids[0]];ref,ir=R[k,base_ids[1]]
 assert b[1:3]==['third','episode'] and ref[1:3]==['third','ref'] and b[4:6]==ref[4:6]==[h,2] and ib<ir<last
 assert set(extra['ids'][2])==set(extra['y'])==set(extra['fire'])
 for key,sid in extra['ids'][2].items():
  z,iz=R[k,sid];assert iz>last and z[1]=='observer' and z[4:6]==[h,2] and b[6]==z[6]
  rules=[r['opts'][t] for t in programs[int(key)]]
  if len(rules)==1:
   assert z[2]=='edit';y=reconstruct(b,ref,z,rules[0],g);hits=[rules[0][0]] if z[10] else []
  else:
   assert z[2]=='whole' and z[7]==rules;tr=z[10];sub=z[11];checks=z[8];assert [t for t,_,_ in checks]==[t for t,_,_ in rules if t<len(sub)]
   d={t:(src,dst) for t,src,dst in rules};hits=[]
   for t,prior,after in checks:
    src,dst=d[t];assert after==sub[t]==(dst if prior==src else prior)
    if prior!=after:hits.append(t)
   cc=cls(dict(tr=b[9]),dict(tr=tr),hits)
   if not hits:assert tr==b[9] and z[9]==b[8]
   y=[cc,uc(z[9],ref[6][7],g)-uc(b[8],ref[6][7],g),int(bool(z[9]&g))-int(bool(b[8]&g))]
  assert y==extra['y'][key] and hits==extra['fire'][key]
 return {int(j) for j in extra['y']}

