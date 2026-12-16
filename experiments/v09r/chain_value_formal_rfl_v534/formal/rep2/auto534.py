from plant534 import *
from run534 import go
if __name__=='__main__':
 go('launch534.py')
 if not Path('RESULTS.json').exists():go('progress534.py')
 if not Path('RESULTS.json').exists():go('complete534.py')
 print(time.ctime(),read('RESULTS.json')['decision'] if Path('RESULTS.json').exists() else 'CHECK_POWER')
