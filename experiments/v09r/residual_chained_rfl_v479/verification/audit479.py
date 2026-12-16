"""Read-only entry point. Keep every frozen computation unchanged.
JSON requires string object keys; Python integers 0/1 become "0"/"1" on export."""
import sys,json,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
import audit479 as original
assert original.D==base and __debug__
assert original.sha("stage0_lock.json")=="fe50860de43fdecf5ef41e16580956d62d968448b9dd6e73b73283637b830d0b"
assert original.sha("RESULTS.json")=="dcead679ec6b18fb8d9221afbb80a717c95f84cd600964fb51b5f8c1eb0d74aa"
r=original.result()
a=r['mechanism']['challenge'];assert set(a['by_mode'])=={0,1}
a['by_mode']={str(i):x for i,x in a['by_mode'].items()}
assert r==original.read('RESULTS')
print('VERIFIED',r['status'],'only by_mode keys canonicalized;',len(r['hashes']),'digests')
