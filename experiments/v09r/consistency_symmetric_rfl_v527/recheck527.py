"""Read-only ledger interface correction. Preserve the original scripts, submissions and grades."""
import audit527,sys
from pathlib import Path
sys.path.insert(0,str(Path('pilot').resolve()))
import checkMemory
base=checkMemory.metrics
def normalized(stream,grade):
 if stream['method']=='clear':
  # As in v526 verifyC.py. This arm alone starts from empty at every block.
  rows=[];total=0
  for b in stream['blocks']:
   assert b['nmem']==sum(v['bit'] is not None for q,v,c in b['log'])
   total+=b['nmem']
   rows.append(dict(b,nmem=total))
  stream=dict(stream,blocks=rows)
 return base(stream,grade)
if __name__=='__main__':
 audit527.check('adapter.lock')
 checkMemory.metrics=normalized
 audit527.main()