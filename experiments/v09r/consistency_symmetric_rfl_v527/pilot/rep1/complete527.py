"""C including both boundary panels. Commit before opening any scoring tape."""
from plant527 import *
from run527 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space527.py spacetrain.py stageC.md complete527.py power527.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble527.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space527.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger527.py power527.py audit527.py verifyB.py verifyA.py roots.json ensemble527.py panelA.py panelB.py panelT.py end527.py verifyEnd.py core527.py plant527.py switch527.py complete527.py'.split())
 go('panelC.py','all')
 go('audit527.py','--cached')
