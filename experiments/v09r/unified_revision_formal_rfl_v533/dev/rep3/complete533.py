"""C including both boundary panels. Commit before opening any scoring tape."""
from plant533 import *
from run533 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space533.py spacetrain.py stageC.md complete533.py power533.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble533.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space533.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger533.py power533.py audit533.py verifyB.py verifyA.py roots.json ensemble533.py panelA.py panelB.py panelT.py end533.py verifyEnd.py core533.py plant533.py switch533.py complete533.py'.split())
 go('panelC.py','all')
 go('audit533.py','--cached')
