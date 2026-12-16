# Only advance with audited passing predecessor; per-stage code lock.
from plant509 import *
from run509 import go,audit
if __name__=='__main__':
 for tag,prev in [('A','T'),('B','A')]:
  if not read('gate'+prev+'.json')['passed']:sys.exit(0)
  files=['advance509.py','gate'+prev+'.json','lock'+prev+'.json','audit509.py','verifyA.py','panel'+tag+'.py','verify'+tag+'.py','r.npz','s.npz','d.npz','retrieval.json','post.npz','stage'+tag+'.md','training.lock','post.lock']
  for k in ('training.lock','post.lock','lockT.json'):check(k)
  seal('lock'+tag+'.json',list(dict.fromkeys(files)))
  go('panel'+tag+'.py');audit(tag)
