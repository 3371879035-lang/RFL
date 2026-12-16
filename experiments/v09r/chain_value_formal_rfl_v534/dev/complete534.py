"""C including both boundary panels. Commit before opening any scoring tape."""
from plant534 import *
from run534 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space534.py spacetrain.py stageC.md complete534.py power534.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble534.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space534.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger534.py power534.py audit534.py verifyB.py verifyA.py roots.json ensemble534.py panelA.py panelB.py panelT.py end534.py verifyEnd.py core534.py plant534.py switch534.py complete534.py'.split())
 go('panelC.py','all')
 go('audit534.py','--cached')
