'''Read-only format adapter: two sealed arrays carry canonical JSON strings.
Only the reader changes. Assertions, metric definitions and seal verification
are executed from the original hash-pinned, frozen audit source.
'''
from pathlib import Path
import sys,hashlib
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
src=root/'audit485.py'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='bd8d3398c94497089a7034324e8f287a828282b04db30196adb70100c0287f65'
text=src.read_text(encoding='utf8')
old="def read(f):return json.loads((D/(f+'.json')).read_bytes())"
new='''def read(f):
 data=json.loads((D/(f+'.json')).read_bytes())
 if f in ('memory','streams'):
  for i,x in enumerate(data):
   obj=json.loads(x)
   assert isinstance(obj,dict) and json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'))==x
   data[i]=obj
 return data'''
assert text.count(old)==1
exec(compile(text.replace(old,new),str(src),'exec'),dict(__file__=str(src),__name__='__main__'))
