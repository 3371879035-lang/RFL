"""Post-audit consistency of all pre-score addenda, power and historical files."""
from audit526 import *
from scipy.stats import nct,binom
from ledger526 import validate_roots
import math
q=read('RESULTS.json')
assert q['decision']=='STOP_POWER' and q['audit']=='VERIFIED'
checks=['lockE.json','lockP.json','erratum.lock','entry.lock','resume.lock','training.done','post.lock','training.checked']
times={f:check(f) for f in checks}
assert times['erratum.lock']<times['entry.lock']<times['resume.lock']
a=Path('panelA.py').read_text()
expected='def grade(row):'+a.split('def grade(row):')[1].split('if __name__')[0].replace('range(501,526)','range(501,525)')
assert Path('score24.py').read_text().endswith(expected)
for k in ['rep1','rep2','rep3']:
 assert sha(k+'/score24.py')==sha('score24.py')
 assert read(k+'/summary.lock')['time']>times['resume.lock']
 assert read(k+'/summary.seal')['time']<read(k+'/summary.open')['time'] or read(k+'/summary.seal')['time']==read(k+'/summary.open')['time']
for f in 'TABC':assert check('lock'+f+'.json')>times['entry.lock']
for tag,k in zip('EPTAB',[7,1,9,7,6]):
 g=q[tag]['gates'];assert len(g)==k and all(g.values())
for tag,k in zip(['mechanism','memory','chain','stream'],[6,3,3,7]):
 g=q['C'][tag]['gates'];assert len(g)==k and all(g.values())
p=q['power']
assert p==read('power.json')
for fam,r in p['tests'].items():
 alpha=.05/len(r)
 for k,v in r.items():
  if k=='Repeat':continue
  s=v['observed'];m=s['n'];rate=s['mean']/2/s['sd']
  def prob(n):return nct.sf(t.isf(alpha,n-1),n-1,rate*math.sqrt(n))
  nn=v['required_valid']
  assert prob(nn)>=.8 and prob(nn-1)<.8
  frame={'mechanism':768,'chain':2048,'stream':512,'memory':512}[v['panel']]
  assert math.ceil(frame*nn/m)==v['needed'] and abs(prob(4096*m//frame)-v['at4096'])<1.e-9
assert p['failed']==['hold','chain_d','loss']
h=p['strict'];assert binom.sf(5,h['needed'],h['half_rate'])>=.8>binom.sf(5,h['needed']-1,h['half_rate'])
prev=Path('../revision_typed_formal_rfl_v525')
files={str(k):sha(k) for k in prev.rglob('*') if k.is_file()}
assert files==read('old.json')
lines=(prev/'SHA256SUMS.txt').read_text().splitlines()
for line in lines:
 digest,name=line.split('  ',1)
 assert files[str(prev/name)]==digest
assert len(lines)==618 and len(files)==619
report=dict(files_in_previous_manifest=len(lines),files_checked_including_manifest=len(files),previous_manifest=sha(prev/'SHA256SUMS.txt'),previous_result=sha(prev/'RESULTS.json'),files_changed=0,score_tapes=[501,524],roots=validate_roots(read('roots.json')),times=times,decision=q['decision'],result=sha('RESULTS.json'))
save('historical_check.json',report)
print(report)