import hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
lines=(d/'SOURCE_SHA256.txt').read_text(encoding='utf8').splitlines()
for line in lines:
 h,f=line.split('  ',1)
 if hashlib.sha256((d/f).read_bytes()).hexdigest()!=h:raise SystemExit(f)
print('Verified',len(lines),'archive files')
