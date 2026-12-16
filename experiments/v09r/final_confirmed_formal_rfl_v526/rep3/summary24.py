from panelA import *
from score24 import grade
if __name__=='__main__':
 check('summary.lock')
 records=jobs(plan,read('roots.json')['sumcheck']);dump('summary.plan',records)
 seal('summary.seal',['summary.lock','summary.plan'])
 put('summary.open',dict(time=time.time(),seal=sha('summary.seal')))
 dump('summary.grade',jobs(grade,records))
 seal('summary.finish',['summary.open','summary.grade'])
