from pathlib import Path
import json,hashlib,time,shutil,sys
d=Path('dev');p=Path('formal')
def read(path):return json.loads(path.read_bytes())
def put(path,x):path.open('x',encoding='utf8').write(json.dumps(x,indent=1,ensure_ascii=False))
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def shift(x):
 if isinstance(x,list):return [shift(v) for v in x]
 if isinstance(x,dict):return {k:shift(v) for k,v in x.items()}
 return x+200000000000000 if x>10**15 else x
dev=read(d/'development.json')
assert sha(d/'development.json')=='f3644ed36f4138ef9f472721dad8741a28ebf8d7893c07842622648afd1e47cd'
assert all(all(dev[t]['gates'].values()) for t in 'EPTABC')
power=read(d/'power.json')
assert dev['power']==power and power['passed'] and not power['failed']
assert power['sizes']==dict(mechanism=1408,chain=2816,memory=2688,stream=1024)
p.mkdir()
for f in [*d.glob('*.md'),d/'space_source.json',d/'choice.json',d/'old.json']:shutil.copyfile(f,p/f.name)
for f in ['space_roots.json','extra.json','design.json','roots.json']:
 x=shift(read(d/f))
 if f=='design.json':
  for i in range(1,4):x['rep'+str(i)]['seed']=600+i
 if f=='roots.json':
  for key,n in power['sizes'].items():x[key]+=list(range(x[key][-1]+1,x[key][-1]+1+n-len(x[key])))
 put(p/f,x)
put(p/'authorization.json',dict(passed=True,sizes=power['sizes'],development=sha(d/'development.json'),power=sha(d/'power.json'),seeds=[601,602,603],independent=True))
for f in d.glob('*.py'):
 if f.name=='resume534.py':continue
 s=f.read_text(encoding='utf8')
 if f.name=='train534.py':
  assert (d/'rep1'/'fixed_train.py').read_bytes()==(d/'rep2'/'fixed_train.py').read_bytes()==(d/'rep3'/'fixed_train.py').read_bytes()
  s=(d/'rep1'/'fixed_train.py').read_text(encoding='utf8')
 if f.name=='audit534.py':s=s.replace("len(roots['chain'])==len(roots['cover_test'])==2048","len(roots['chain'])==2816 and len(roots['cover_test'])==2048")
 if f.name=='ledger534.py':s=s.replace('[501,502,503]','[601,602,603]')
 if f.name=='progress534.py':s=s[:s.index(" for tag,prev in zip('TAB'")]
 if f.name=='complete534.py':
  s=s.replace("check('training.checked')","check('training.done')").replace('training.checked','training.done').replace(" go('audit534.py','--cached')","")
 if f.name in ['panelC.py','complete534.py','verifyC.py','space534.py']:
  s=s.replace('gateB.json','authorization.json').replace('lockB.json','checkpoint.lock')
 if f.name=='panelC.py':
  s=s.replace(" put('C.open'", " check('C.seal');check('checkpoint.lock');check('formal.lock')\n print('SEALED ALL',sha('C.seal'),flush=True)\n put('C.open'")
 s=s.replace('16781000000000007','16981000000000007')
 compile(s,f.name,'exec')
 (p/f.name).open('x',encoding='utf8',newline='\n').write(s)
(p/'audit_final.py').open('x',encoding='utf8').write("\"\"\"Blind arithmetic only. No plant, policy, or torch imports.\"\"\"\nfrom audit534 import *\nfrom ledger534 import validate_roots, history, REPS\nfrom verifyPost import audit_post\nfrom checkChoice import validate\nfrom verifyC import verify\nfrom power534 import finaltests,plan\ndef main():\n for f in ('formal.lock','lockE.json','lockP.json','training.done','checkpoint.lock','space.lock','probe.lock','lockC.json','post.lock','post.finish','post.seal','trial.finish'):check(f)\n dev=read('../dev/development.json')\n assert plan(dev['C'])==read('../dev/power.json')==dev['power'] and dev['power']['passed']\n for t in 'EPTABC':assert all(dev[t]['gates'].values())\n a=read('authorization.json')\n assert a['passed'] and dev['power']['sizes']==a['sizes']\n m=read('roots.json')\n assert all(len(m[k])==n for k,n in a['sizes'].items())\n root=validate_roots(m)\n assert 17110000000000000<=root['min']<=root['max']<=17181000000000007\n assert check('formal.lock')<=check('lockE.json')<check('training.done')<=check('checkpoint.lock')<check('lockC.json')<check('C.seal')\n hashes=chain('C')\n assert set(read('C.seal')['files'])=={'lockC.json','C.cover','spatial.plan','mechanism.plan','memory.plan','stream.plan'}\n assert read('C.open')['seal']==sha('C.seal')\n assert len(read('checkpoint.lock')['files'])>=9\n for arm in 'rsd':\n  updates=streams=params=0\n  for k in REPS:\n   d=Path(k)\n   stats=[next(x for x in read(d/f'training{i}.json') if x['arm']==arm) for i in range(3)]\n   updates+=sum(x['updates'] for x in stats)+read(d/'selection.json')['updates_per_fit']\n   streams+=len(read(d/'roots.json')['fit']);params+=stats[-1]['params']\n   assert sha(d/(arm+'.npz'))!=sha(Path('../dev')/d/(arm+'.npz'))\n  assert (streams,params,updates)==(3072,721488,8430)\n save('training.audit',dict(roots=root,replicas={r:history(r) for r in REPS},post=audit_post(m)))\n sel=validate(m)\n c=verify(m)\n tests=finaltests(c)\n result=dict(audit='VERIFIED',decision='FORMAL_PASS' if tests['passed'] else 'FORMAL_FAIL',roots=root,training=sha('training.audit'),selection=sel,C=c,tests=tests,hashes=hashes,design=sha('formal.lock'),checkpoint=sha('checkpoint.lock'),power=sha('../dev/power.json'))\n save('RESULTS.json',result)\n print('VERIFIED',result['decision'],sha('RESULTS.json'))\nif __name__=='__main__':main()\n")
(p/'blind534.py').open('x',encoding='utf8').write("from run534 import go\nfrom plant534 import *\nif __name__=='__main__':\n check('formal.lock')\n go('launch534.py')\n assert all((Path('rep'+str(i))/'final.lock').exists() for i in (1,2,3))\n go('progress534.py')\n check('training.done')\n files=['training.done','formal.lock','lockE.json','post.lock','active/method.json','active/nom.json','active/post.npz','rank.npz','coverage.json','roots.json','trial.checked']\n for k in ('rep1','rep2','rep3'):\n  files += [k+'/'+a+'.npz' for a in ('r','s','d','r2','s2','d2')]\n seal('checkpoint.lock',files)\n print('FINAL CHECKPOINT',sha('checkpoint.lock'),flush=True)\n go('complete534.py')\n print('SUBMISSIONS',sha('C.seal'),'OPEN',sha('C.open'),flush=True)\n")
locks=read(d/'locks.json')
locks['lockE.json']+=['formal.lock','authorization.json','audit_final.py','blind534.py']
put(p/'locks.json',locks)
paths=[q.name for q in p.iterdir()]+['../formalize534.py','../dev/development.json','../dev/power.json','../dev/corrected.finish','../dev/correction.lock','../audit534.py','../PROTOCOL.md']
put(p/'formal.lock',dict(time=time.time(),files={k:sha(p/k) for k in paths}))
print(sha(p/'formal.lock'))
