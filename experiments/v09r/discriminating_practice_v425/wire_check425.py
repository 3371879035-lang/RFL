# Directed reconciliation only: the first validator completed its per-case checks and emitted empty cases,
# then failed comparing a JSON dictionary with unrepresented zero counters. Never rerun its native signal.
from exam425 import *
from audit416 import frames
o=P25/'wire1';s=read(o/'start.json');e=read(o/'exit.json')
assert s['versions']['audit425.py']==sha(o/'original_audit425.py') and e['complete'] and not (o/'audit.json').exists()
assert all(h==sha(P25/n) for n,h in s['versions'].items() if n!='audit425.py')
with gzip.open(o/'cases_0.json.gz','rt',encoding='utf8') as f:assert json.load(f)==[]
ct=Counter();ph=Counter();ids=set()
for k in 'UT':
 fo=o/'capture'/'0'/f'window_0_{k}';rows=read(fo/'records.json')['rows'];_,_,ms,p=frames(fo,k);ph.update(p);ids.update(r['rt'] for r in rows.values());by=lambda nm:next(a[1] for _,a in ms if a[0]==nm)
 el=[r for r in rows.values() if 'common19'in r];gr=by('fund19');ct.update(ordinary=len(rows),failed=sum(r['failed'] for r in rows.values()),eligible=len(el),opened=sum(r['base']<0 for r in el),supported=sum(r['base']>=0 for r in el),funded0=len(gr['0']),funded1=len(gr['1']));sv=by('ask5');ct.update(screen=len(sv))
 for _,a in ms:
  if a[0]!='seen5':continue
  u,kk,b=a[1:];v=sv[u];q=v['q'];af,ae=v['full'][b][kk],v['eight'][b][kk];ct.update(binary_disputes={af,ae}=={-1,q},binary_agreements=af==ae and ae in (-1,q))
 assert by('ask6')==by('ask7')==by('seal425')=={} and by('end425')==0 and not any(any(n in r for n in ('t6','t7','held425')) for r in rows.values())
native=e['workers'][0];missing=set(native['counts'])-set(ct);assert missing=={'primary','secondary','held_pairs'} and all(native['counts'][n]==0 for n in missing)
assert dict(native['counts'])!=dict(ct) and Counter(native['counts'])==ct and native['physical']==ph
dump(o/'wire_ids.json',sorted(ids));dump(o/'audit.json',dict(complete=True,wire=True,stage_reached='t5; no participant selected, NOT a live t6/t7 check',counts=ct,native_counts=native['counts'],raw_missing_zero_keys=sorted(missing),physical=ph,original_audit=sha(o/'original_audit425.py'),existing_per_case_output=sha(o/'cases_0.json.gz'),exit_sha=sha(o/'exit.json'),reconciliation=sha(P25/'wire_check425.py'),native_reruns=0));print('Only differences:',sorted(missing),dict(ct),flush=True)
