"""C including both boundary panels. Commit before opening any scoring tape."""
from plant530 import *
from run530 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space530.py spacetrain.py stageC.md complete530.py power530.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble530.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space530.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger530.py power530.py audit530.py verifyB.py verifyA.py roots.json ensemble530.py panelA.py panelB.py panelT.py end530.py verifyEnd.py core530.py plant530.py switch530.py complete530.py'.split())
 go('panelC.py','all')
 go('auditTick530.py','--cached')
