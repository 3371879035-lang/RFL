from run526 import *
if __name__=='__main__':
 for k in ('rep1','rep2','rep3'):
  check('erratum.lock')
  assert Path(k,'summary.lock','PAUSED.txt').is_file() and b'PermissionError: [Errno 13] Permission denied:' in Path(k+'.log').read_bytes()[-250:]
  os.chdir(k)
  check('lockE.json');check('post.lock');check('post.finish')
  assert not Path('summary.plan').exists() and not Path('final.lock').exists()
  Path('summary.lock').rename('pause_record')
  seal('summary.lock',read('locks.json')['summary.lock']+['score24.py','summary24.py','../erratum.lock','pause_record/PAUSED.txt'])
  go('summary24.py');go('verifyCross.py','summary')
  seal('final.lock',['summary.lock','summary.audit','training.lock','align.lock','cv.fit','post.lock','post.finish','active/post.npz','r.npz','d.npz','s.npz','coverage.json','replica.json','cal.json','training2.json','selection.json'])
  os.chdir('..')
