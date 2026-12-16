"""C including both boundary panels. Commit before opening any scoring tape."""
from plant532 import *
from run532 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space532.py spacetrain.py stageC.md complete532.py power532.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble532.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space532.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger532.py power532.py audit532.py verifyB.py verifyA.py roots.json ensemble532.py panelA.py panelB.py panelT.py end532.py verifyEnd.py core532.py plant532.py switch532.py complete532.py'.split())
 go('panelC.py','all')
 go('audit532.py','--cached')
