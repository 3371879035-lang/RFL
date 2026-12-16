from run529 import *
import shutil
def tail():
 go('parallel529.py','2')
 freeze('cv.lock');go('contrast529.py');go('private529.py');go('verifyCV.py')
 freeze('post.lock');go('post529.py');go('sample529.py','3')
 seal('terminal.lock',['fork.lock','cv.fit','post.lock','post.finish','active/post.npz','r.npz','d.npz','s.npz','coverage.json','replica.json','cal.json','training2.json','selection.json'])
if __name__=='__main__':
 if len(sys.argv)>1:tail();sys.exit()
 seal('pilot.lock',['../../PILOT.md']+[q.name for q in Path().iterdir() if q.suffix in ('.py','.json') and q.name!='choice.json'])
 seal('lockE.json',['pilot.lock'])
 freeze('supp.lock');go('chaintrain529.py')
 freeze('training.lock')
 for k in '012':
  go('sample529.py',k)
  if k!='2':go('parallel529.py',k)
 freeze('lockScope.json');go('scope529.py');go('verifyScope.py')
 freeze('align.lock');go('mix529.py')
 p=Path('../pair');p.mkdir()
 items=[f.name for f in Path().iterdir() if f.is_file() and f.name!='choice.json']
 for a in items:shutil.copyfile(a,p/a)
 put(p/'choice.json',dict(pair=True))
 seal('fork.lock',items+['choice.json'])
 put(p/'fork.lock',dict(time=time.time(),files=dict(read('fork.lock')['files'],**{'choice.json':sha(p/'choice.json')})))
 os.environ['RFL_CPU']='7'
 dest=str(p.resolve())
 with open('../pair.log','x') as log:
  q=subprocess.Popen([sys.executable,'-B','-u','pilotfit.py','tail'],cwd=dest,env=dict(os.environ,TEMP=dest,TMP=dest),stdout=log,stderr=subprocess.STDOUT)
  tail()
  assert q.wait()==0
 print('BOTH DONE')
