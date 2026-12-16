"""Only bridge the audit reader's alternate lock filename, before T.
No refitting, rescoring or changes to pre-existing freeze files.
"""
from run509 import *
check('summary.lock');check('summary.seal');check('summary.finish')
with open('locksummary.json','xb') as out:out.write(Path('summary.lock').read_bytes())
assert sha('summary.lock')==sha('locksummary.json')
go('verifyCross.py','summary')
seal('resume.lock',['resume509.py','locksummary.json','summary.lock','summary.audit'])
freeze('lockT.json');go('panelT.py');audit('T')
go('advance509.py')
