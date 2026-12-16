"""C including both boundary panels. Commit before opening any scoring tape."""
from plant534 import *
from run534 import go
if __name__=='__main__':
 assert read('authorization.json')['passed']
 check('training.done');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json authorization.json space534.py spacetrain.py stageC.md complete534.py power534.py'.split())
 seal('probe.lock','probe.md panelC.py space.lock checkpoint.lock ensemble534.py authorization.json post.lock training.done'.split())
 go('panelC.py','fit')
 go('space534.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md authorization.json checkpoint.lock probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.done post.lock post.finish panelC.py verifyC.py ledger534.py power534.py audit534.py verifyB.py verifyA.py roots.json ensemble534.py panelA.py panelB.py panelT.py end534.py verifyEnd.py core534.py plant534.py switch534.py complete534.py'.split())
 go('panelC.py','all')

