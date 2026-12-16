"""Post-gate descriptive tables, no simulator or trained model. Not acceptance tests."""
import json
from collections import Counter
from pathlib import Path
d=Path(__file__).resolve().parent
def describe():
 z=json.loads((d/'probe.json').read_bytes());rows=[r for v in z for r in v['rows']]
 tally=lambda xs:dict(sorted(Counter(xs).items()))
 return dict(first_edit_request_to_replacement=tally('%d->%d'%(p[0],p[3]) for v in z for p in v['pre']['first']['pg']),first_pointer=tally(str(v['pre']['first']['pointer']) for v in z),baseline_to_tested_bits=tally('%d->%d'%(r['old']['bit'],r['tested']['bit']) for r in rows),roots_with_any_both_failed=sum(any(r['old']['bit']==0 for r in v['rows']) for v in z),roots_with_any_second_change=sum(any(r['second']['true']['pg']!=r['second']['shuffle']['pg'] for r in v['rows']) for v in z))
if __name__=='__main__':print(json.dumps(describe(),indent=2))

