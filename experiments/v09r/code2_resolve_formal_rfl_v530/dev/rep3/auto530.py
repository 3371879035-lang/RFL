from plant530 import *
from run530 import go
if __name__=='__main__':
 go('launch530.py')
 if not Path('RESULTS.json').exists():go('progress530.py')
 if not Path('RESULTS.json').exists():go('complete530.py')
 print(time.ctime(),read('RESULTS.json')['decision'] if Path('RESULTS.json').exists() else 'CHECK_POWER')
