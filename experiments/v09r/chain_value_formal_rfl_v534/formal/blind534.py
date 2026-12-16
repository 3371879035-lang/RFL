from run534 import go
from plant534 import *
if __name__=='__main__':
 check('formal.lock')
 go('launch534.py')
 assert all((Path('rep'+str(i))/'final.lock').exists() for i in (1,2,3))
 go('progress534.py')
 check('training.done')
 files=['training.done','formal.lock','lockE.json','post.lock','active/method.json','active/nom.json','active/post.npz','rank.npz','coverage.json','roots.json','trial.checked']
 for k in ('rep1','rep2','rep3'):
  files += [k+'/'+a+'.npz' for a in ('r','s','d','r2','s2','d2')]
 seal('checkpoint.lock',files)
 print('FINAL CHECKPOINT',sha('checkpoint.lock'),flush=True)
 go('complete534.py')
 print('SUBMISSIONS',sha('C.seal'),'OPEN',sha('C.open'),flush=True)
