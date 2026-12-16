"""Numerical-only entry point. Public ninth coordinate is elapsed frame, zero based."""
from audit530 import *
def corrected():
 check('tick.lock')
 for src,dest in [('verifyA','verifyTick'),('checkA530','checkTick')]:
  original=Path(src+'.py').read_text(encoding='utf8')
  clause="lo<=s[j]<=hi and b!=dest for s,b in zip(H['state'],H['request'])"
  fix="lo<=(*s,tick)[j]<=hi and b!=dest for tick,(s,b) in enumerate(zip(H['state'],H['request']))"
  assert original.count(clause)==1 and Path(dest+'.py').read_text(encoding='utf8')==original.replace(clause,fix)
 import verifyTick,checkTick
 sys.modules['verifyA']=verifyTick
 sys.modules['checkA530']=checkTick
if __name__=='__main__':
 corrected()
 assert not {'core530','plant530','torch'}&sys.modules.keys()
 main()
