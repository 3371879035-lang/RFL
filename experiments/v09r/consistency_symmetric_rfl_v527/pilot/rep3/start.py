from run527 import *
if __name__=='__main__':
 seal('cv.lock',[f.name for f in Path('.').iterdir() if f.is_file() and f.suffix in ('.py','.npz','.json')]+['../../PILOT.md'])
 go('contrast527.py');go('private527.py');go('off.py')
 seal('frozen.lock',['cv.fit','off_r2.npz','cv.lock'])
