"""C including both boundary panels. Commit before opening any scoring tape."""
from plant529 import *
from run529 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space529.py spacetrain.py stageC.md complete529.py power529.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble529.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space529.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger529.py power529.py audit529.py verifyB.py verifyA.py roots.json ensemble529.py panelA.py panelB.py panelT.py end529.py verifyEnd.py core529.py plant529.py switch529.py complete529.py'.split())
 go('panelC.py','all')
 go('audit529.py','--cached')
