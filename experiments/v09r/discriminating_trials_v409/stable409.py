import numpy as np
from open_policy409 import OpenInquiry
class StableInquiry(OpenInquiry):
 def __init__(self,bank,tr,g,slate):
  super().__init__(bank,tr,g,slate);a=self.s.direct;d=self.s.v-self.s.v[:,a,None]
  adv=np.einsum('r,rqo,ra->qoa',self.s.w,self.p,d,optimize=True)
  self.gain=adv.max(-1).sum(1)
 def ask(self,rand):
  q=int(self.gain.argmax());return dict(open_value=q,six_value=int(self.gain[:6].argmax()),raw_open=int(self.val.argmax()),raw_six=int(self.val[:6].argmax()),direct3=self.s.direct,mask_open=q,self_open=q)

