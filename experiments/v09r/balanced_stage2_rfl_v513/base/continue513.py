"""Stage launcher after shared simulation/training. No scores examined before commitments."""
from run513 import *
while not Path('cv.finish').exists() or not Path('align/training2.json').exists():time.sleep(10)
time.sleep(2)
check('parallel.lock')
seal('pair.lock',['parallel.lock','align/training2.json','training2.json','continue513.py','cv.finish']+
     [d+'base_'+a+'2.npz' for a in 'rsd' for d in ('','align/')])
freeze('lockX.json')
go('runX.py')
audit('X')
go('choose513.py')
