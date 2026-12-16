# Windows scope lock filename erratum only. Run from v519 directory.
import sys,os
sys.path.insert(1,os.getcwd())
import verifyScope
import runpy
from audit519 import check
check('lockScope.json')
runpy.run_path('audit519.py',run_name='__main__')
