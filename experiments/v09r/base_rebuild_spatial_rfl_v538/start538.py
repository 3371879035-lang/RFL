"""Freeze the unique recipe, then run independent stage(s)."""
from audit538 import *
import subprocess
if __name__=='__main__':
 check_pilot()
 winner=read('pilot/selection.json')['choice']
 with open('PROTOCOL.md','x',encoding='utf8') as f:
  for name in ('MAIN.md','ADDENDUM.md'):
   f.write(Path(name).read_text(encoding='utf8')+'\n')
  f.write('## 冻结选择\n唯一配置 '+winner+'，先导选择记录 SHA-256 '+sha('pilot/selection.json')+'。\n')
 print('frozen',winner,sha('PROTOCOL.md'),flush=True)
 subprocess.run([sys.executable,'-B','-u','run538.py'],check=True)
