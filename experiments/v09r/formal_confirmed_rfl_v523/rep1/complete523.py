"""C including both boundary panels. Commit before opening any scoring tape."""
from plant523 import *
from run523 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space523.py spacetrain.py stageC.md complete523.py power523.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble523.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space523.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger523.py power523.py audit523.py verifyB.py verifyA.py roots.json ensemble523.py panelA.py panelB.py panelT.py end523.py verifyEnd.py core523.py plant523.py switch523.py complete523.py'.split())
 go('panelC.py','all')
 go('audit523.py','--cached')
