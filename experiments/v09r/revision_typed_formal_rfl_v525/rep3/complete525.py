"""C including both boundary panels. Commit before opening any scoring tape."""
from plant525 import *
from run525 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space525.py spacetrain.py stageC.md complete525.py power525.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble525.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space525.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger525.py power525.py audit525.py verifyB.py verifyA.py roots.json ensemble525.py panelA.py panelB.py panelT.py end525.py verifyEnd.py core525.py plant525.py switch525.py complete525.py'.split())
 go('panelC.py','all')
 go('audit525.py','--cached')
