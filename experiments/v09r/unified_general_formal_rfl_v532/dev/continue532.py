"""Resume already graded training pool. d_summary not among the 5 fit keys."""
import ensemble532
from plant532 import *
from switch532 import nomination,ranks
from post532 import train
from progress532 import block,audit,REPS
from run532 import go
from select532 import compare
# Windows spawned workers: only for the unconsumed d_summary record in trial.
ranks()['d_summary']=ranks()['d']
if __name__=='__main__':
 check('lockE.json');check('post.lock');check('post.seal')
 assert read('post.open')['seal']==sha('post.seal') and not Path('trial.lock').exists()
 seal('resume.lock',['continue532.py','post.seal','post.open','post.grade','rank.npz','execution.log','post.lock'])
 rows=raw('post.plan');y=raw('post.grade')
 from rankcheck import check_rank
 check_rank(rows,y)
 co=dict(np.load('rank.npz'))
 for g in rows:
  for k,u in g['arms'].items():
   if k=='d_summary':continue
   u.update(nomination(u['out'],u['q'],g['v']['bit'],co[k][g['r']%4]))
 train(rows,y);train(rows,y,'typed_',True)
 seal('post.finish',['resume.lock','rank.npz','post.open','post.grade','oof.pkl','post.npz','typed_oof.pkl','typed_post.npz'])
 del rows,y
 compare()
 go('checkChoice.py')
 freeze=['rank.npz','rank.audit','post.lock','post.seal','post.finish','post.npz','active/post.npz','coverage.json','trial.finish','trial.checked','active/method.json']
 seal('training.done',freeze)
 for tag,prev in zip('TAB',['training.done','gateT.json','gateA.json']):
  check('post.lock')
  seal('lock'+tag+'.json',freeze+[prev,'training.done'])
  if tag=='T':block('T')
  else:go('ensemble532.py',tag)
  audit(tag!="T")
  if tag=="T":seal("training.checked",["training.audit","training.done","T.finish"])
  if not read('gate'+tag+'.json')['passed']:sys.exit()
 go('complete532.py')
