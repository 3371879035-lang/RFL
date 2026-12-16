"""C including both boundary panels. Commit before opening any scoring tape."""
from plant522 import *
from run522 import go
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space522.py spacetrain.py stageC.md complete522.py power522.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock lockB.json ensemble522.py gateB.json post.lock training.checked'.split())
 go('panelC.py','fit')
 go('space522.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelC.py verifyC.py ledger522.py power522.py audit522.py verifyB.py verifyA.py roots.json ensemble522.py panelA.py panelB.py panelT.py end522.py verifyEnd.py core522.py plant522.py switch522.py complete522.py'.split())
 go('panelC.py','all')
 go('audit522.py','--cached')
