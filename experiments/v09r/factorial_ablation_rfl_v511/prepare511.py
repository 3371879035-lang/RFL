from alt511 import *
if __name__=='__main__':
 names=['00','10','11_gen']
 check('alternates.lock');check('cv.fit')
 seal('presets.lock',['cv.fit','match511.py','alt511.py','prepare511.py','post511.py','sample511.py','verifyF.py','panelF.py','factor511.py'])
 if not Path('11_gen').exists():
  subprocess.run([sys.executable,'-B','-u','alt511.py','finish'],check=True)
 while not Path('post.seal').exists():time.sleep(2)
 check('post.seal')
 for name in names:
  run(name,['match511.py'])
  run(name,['sample511.py','3'])
 seal('prepared.json',['presets.lock']+[str(Path(k)/n) for k in names for n in ('training2.json','cv.fit','selection.json','post.lock','post.seal','post.finish','cal.json','r.npz','s.npz','d.npz')])
