from plant532 import *
from run532 import go
if __name__=='__main__':
 go('launch532.py')
 if not Path('RESULTS.json').exists():go('progress532.py')
 if not Path('RESULTS.json').exists():go('complete532.py')
 print(time.ctime(),read('RESULTS.json')['decision'] if Path('RESULTS.json').exists() else 'CHECK_POWER')
