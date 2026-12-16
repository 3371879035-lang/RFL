"""Never opens T unless the training holdout selection audit returns passed=True."""
from run511 import *
import shutil
names=['00','10','11_gen']
def verify_selected():
 f=read('gateF.json')
 assert f['passed']
 choice=f['report']['choice']
 src=Path(choice if choice!='11_all' else '.')
 Path('active').mkdir()
 for n in ['s.npz','r.npz','d.npz','post.npz']:
  shutil.copyfile(src/n,Path('active')/n)
  assert sha(src/n)==sha(Path('active')/n)
 put('active/source.json',dict(winner=choice,proof=sha('gateF.json')))
 seal('lockT.json',read('locks.json')['lockT.json']+['F.finish','gateF.json','lockF.json']+[str(k) for k in Path('active').glob('*')])
 go('panelT.py');audit('T')
 go('advance511.py')
if __name__=='__main__':
 check('alternates.lock');check('summary.finish')
 if not Path('prepared.json').exists():go('prepare511.py')
 check('prepared.json')
 seal('lockF.json',['gateP.json','factor511.py','panelF.py','verifyF.py','alternates.lock','prepared.json','summary.audit','summary.finish','cv.audit','selection.json','cv.fit','post.finish','post.seal','training.lock','cal.json','r.npz','s.npz','d.npz','match511.py','prepare511.py']+[
 str(Path(k)/n) for k in names for n in ('training2.json','cv.fit','selection.json','post.lock','post.seal','post.finish','cal.json','r.npz','s.npz','d.npz')])
 go('panelF.py');audit('F')
 verify_selected()
