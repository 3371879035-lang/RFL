"""Resume open pilot after missing z: recover environment schedule only at scorer boundary."""
from plant527 import *
from end527 import score
if __name__=='__main__':
 check('compare.lock');check('chain.seal')
 assert read('chain.open')['seal']==sha('chain.seal') and not Path('chain.grade').exists()
 seal('score_adapter.lock',['gradeOnly.py','end527.py','chains.log','chain.open','chain.seal'])
 pp=raw('chain.plan')
 for h in pp:
  z=native.schedule(h['r'],'flow',1)[0]
  assert play(task(h['r'],0,11,z))==h['o']
  h['z']=z
 dump('chain.grade',jobs(score,pp))
 seal('chain.finish',['chain.open','chain.grade','score_adapter.lock'])