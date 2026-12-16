"""C including both boundary panels. Commit before opening any scoring tape."""
from plant524 import *
from run524 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space524.py spacetrain.py stageC.md complete524.py power524.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble524.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space524.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger524.py power524.py audit524.py verifyB.py verifyA.py roots.json ensemble524.py panelA.py panelB.py panelT.py end524.py verifyEnd.py core524.py plant524.py switch524.py complete524.py'.split())
 go('panelC.py','all')
 go('audit524.py','--cached')
