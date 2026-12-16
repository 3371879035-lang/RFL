from receipt_net395 import Response as CostResponse, NAMES as OLDNAMES
from ports395 import uof,np
# Wire convention here is (reference, natural, candidate). Previously shared UT assumes (reference, a, b).
GAIN=np.array([[uof(t//16,t%4,g)-uof(t//16,t//4%4,g) for t in range(64)] for g in range(4)],np.float32)
NAMES=OLDNAMES+('reversed_open','reversed_live')
class Response(CostResponse):
 def tables(self,x,g):
  t=super().tables(x,g)
  for name,pr in t['term'].items():
   t['u'][name]=np.einsum('nkaz,nz->nka',pr,GAIN[g]) if pr is not None else -t['u'][name]
  return t
 def precommit(self,out,uniforms):
  o=super().precommit(out,uniforms);v=out['u']['process'];p=out['pi']
  o.update(reversed_open=self.positive(-np.einsum('nk,nka->na',p,v)),reversed_live=self.positive(-v))
  return o
