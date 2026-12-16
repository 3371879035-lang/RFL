"""Post-lock independent reader correction. Original audit484.py stays byte-for-byte locked.
The prediction vector was checked against the 4-fold mean but check_value returned fold 0.
No change to ledger, model, cost, denominators, gates or intervals.
"""
import hashlib
from pathlib import Path
src=Path(__file__).with_name('audit484.py')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='a4edfc40bd16ae31d3422b2c808df5694547b80e8d81ecee4a4f259c024b0b79'
code=src.read_text(encoding='utf8')
assert code.count('return float(joint[0])')==1
fixed=code.replace('return float(joint[0])','return float(joint.mean())')
# Preserve JSON scalar values; Python's encoder does not accept numpy.int64.
fixed=fixed.replace('allow_nan=False','allow_nan=False,default=lambda x:x.item()')
exec(compile(fixed,str(src),'exec'),dict(__file__=str(src),__name__='__main__'))
