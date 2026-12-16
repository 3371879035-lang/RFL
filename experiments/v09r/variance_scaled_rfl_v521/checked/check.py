# Separate entry: retain the original immutable auditor and correct the offline display-temperature check only.
import sys,os,runpy
sys.path.insert(1,os.getcwd())
from pathlib import Path
import hashlib,json
for f,digest in json.loads(Path('checked.lock').read_bytes())['files'].items():
 assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
runpy.run_path('audit521.py',run_name='__main__')
