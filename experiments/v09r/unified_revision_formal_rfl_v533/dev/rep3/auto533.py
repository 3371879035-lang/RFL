from plant533 import *
from run533 import go
if __name__=='__main__':
 go('launch533.py')
 if not Path('RESULTS.json').exists():go('progress533.py')
 if not Path('RESULTS.json').exists():go('complete533.py')
 print(time.ctime(),read('RESULTS.json')['decision'] if Path('RESULTS.json').exists() else 'CHECK_POWER')
