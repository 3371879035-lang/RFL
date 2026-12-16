"""Blind arithmetic only. No plant, policy, or torch imports."""
from audit534 import *
from ledger534 import validate_roots, history, REPS
from verifyPost import audit_post
from checkChoice import validate
from verifyC import verify
from power534 import finaltests,plan
def main():
 for f in ('formal.lock','lockE.json','lockP.json','training.done','checkpoint.lock','space.lock','probe.lock','lockC.json','post.lock','post.finish','post.seal','trial.finish'):check(f)
 dev=read('../dev/development.json')
 assert plan(dev['C'])==read('../dev/power.json')==dev['power'] and dev['power']['passed']
 for t in 'EPTABC':assert all(dev[t]['gates'].values())
 a=read('authorization.json')
 assert a['passed'] and dev['power']['sizes']==a['sizes']
 m=read('roots.json')
 assert all(len(m[k])==n for k,n in a['sizes'].items())
 root=validate_roots(m)
 assert 17110000000000000<=root['min']<=root['max']<=17181000000000007
 assert check('formal.lock')<=check('lockE.json')<check('training.done')<=check('checkpoint.lock')<check('lockC.json')<check('C.seal')
 hashes=chain('C')
 assert set(read('C.seal')['files'])=={'lockC.json','C.cover','spatial.plan','mechanism.plan','memory.plan','stream.plan'}
 assert read('C.open')['seal']==sha('C.seal')
 assert len(read('checkpoint.lock')['files'])>=9
 for arm in 'rsd':
  updates=streams=params=0
  for k in REPS:
   d=Path(k)
   stats=[next(x for x in read(d/f'training{i}.json') if x['arm']==arm) for i in range(3)]
   updates+=sum(x['updates'] for x in stats)+read(d/'selection.json')['updates_per_fit']
   streams+=len(read(d/'roots.json')['fit']);params+=stats[-1]['params']
   assert sha(d/(arm+'.npz'))!=sha(Path('../dev')/d/(arm+'.npz'))
  assert (streams,params,updates)==(3072,721488,8430)
 save('training.audit',dict(roots=root,replicas={r:history(r) for r in REPS},post=audit_post(m)))
 sel=validate(m)
 c=verify(m)
 tests=finaltests(c)
 result=dict(audit='VERIFIED',decision='FORMAL_PASS' if tests['passed'] else 'FORMAL_FAIL',roots=root,training=sha('training.audit'),selection=sel,C=c,tests=tests,hashes=hashes,design=sha('formal.lock'),checkpoint=sha('checkpoint.lock'),power=sha('../dev/power.json'))
 save('RESULTS.json',result)
 print('VERIFIED',result['decision'],sha('RESULTS.json'))
if __name__=='__main__':main()
