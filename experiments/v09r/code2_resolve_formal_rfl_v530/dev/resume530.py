"""After an obsolete 8-column-only checker raised IndexError. Do not refit or rescore."""
from auditTick530 import corrected
corrected()
from verifyCross import check_summary
from audit530 import *
import os,subprocess,time
def seal(f,files):
 save(f,dict(time=time.time(),files={i:sha(i) for i in files}))
for rep in ['rep1','rep2','rep3']:
 os.chdir(rep)
 check('lockE.json');check('summary.finish');check('summary.lock')
 save('summary.audit',check_summary(read('roots.json')))
 if not Path('final.lock').exists():
  seal('final.lock',['summary.lock','summary.audit','training.lock','align.lock','cv.fit','post.lock','post.finish','active/post.npz','r.npz','s.npz','d.npz','coverage.json','replica.json','cal.json','training2.json','selection.json','../tick.lock'])
 check('final.lock');print(rep,'summary verified',flush=True)
 os.chdir('..')
subprocess.run([sys.executable,'-B','-u','progressTick530.py'],check=True)
if not Path('RESULTS.json').exists():subprocess.run([sys.executable,'-B','-u','completeTick530.py'],check=True)
