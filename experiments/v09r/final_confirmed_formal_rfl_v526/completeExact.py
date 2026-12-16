"""C including both boundary panels. Commit before opening any scoring tape."""
from plant526 import *
from run526 import go
if __name__=='__main__':
 check('erratum.lock');check('entry.lock')
 assert read('gateB.json')['passed']
 check('training.checked');check('post.lock');check('lockE.json')
 seal('space.lock','space_roots.json space_source.json gateB.json space526.py spacetrain.py stageC.md complete526.py power526.py'.split())
 seal('probe.lock','probe.md panelCExact.py space.lock lockB.json ensembleExact.py gateB.json post.lock training.checked'.split())
 go('panelCExact.py','fit')
 go('space526.py','fit')
 go('spacetrain.py','0')
 seal('lockC.json','stageC.md PROTOCOL.md gateB.json lockB.json probe.lock probe.train probe.coef space.lock sr.npz ss.npz parity.json spacefit.pkl space_train.json training.checked post.lock post.finish panelCExact.py verifyC.py ledger526.py power526.py audit526.py verifyB.py verifyA.py roots.json ensembleExact.py panelA.py panelB.py panelT.py end526.py verifyEnd.py core526.py plant526.py switch526.py complete526.py'.split())
 go('panelCExact.py','all')
 go('audit526.py','--cached')
