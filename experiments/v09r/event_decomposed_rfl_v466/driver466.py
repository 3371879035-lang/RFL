import argparse,sys,time
from functools import partial
from trials466 import *
CORE=['PROTOCOL.md','METHOD.md','native466.py','model466.py','learn466.py','trials466.py','driver466.py','audit466.py']
def verify(f):
 for name,h in rd(f)['files'].items():assert sha(name)==h,name
def initialize():
 files={x:sha(x) for x in CORE}
 # Hash transitive imported repository modules (exclude this experiment and installed libraries).
 root=D.parents[2];legacy={}
 for mod in tuple(sys.modules.values()):
  f=getattr(mod,'__file__',None)
  if f:
   p=Path(f).resolve()
   if root in p.parents and D not in p.parents and p.is_file() and p.suffix=='.py':legacy[os.path.relpath(p,D)]=sha(p)
 put('stage0_lock.json',dict(files={**files,**legacy},roots={k:[v.start,v.stop-1] for k in SPLITS if (v:=roots(k))},torch=torch.__version__,python=sys.version))
def local_probe(r):
 global NETWORK
 if 'NETWORK' not in globals():NETWORK=loadnet('short_rfl')
 return forks(r,NETWORK)
def formal_comm(item):
 global MODELS
 if 'MODELS' not in globals():MODELS=[loadnet('train_rfl'),loadnet('train_ordinary')]
 task,r=item
 if task=='mech':return dict(root=r,forks=forks(r,MODELS[0]),transfer=transfer(r,MODELS[0]))
 return dict(root=r,arms=[live(r,net) for net in MODELS])
def formal_grade(x):
 if 'forks' in x:return dict(root=x['root'],chain=verify_branches(x['forks']),transfer=grade_transfer(x['root'],x['transfer']))
 return dict(root=x['root'],arms=[grade_live(x['root'],arm) for arm in x['arms']])
def gather(fn,seq,k=4):
 with ProcessPoolExecutor(max_workers=k) as pool:return list(pool.map(fn,seq,chunksize=3))
def main(stage):
 if stage=='init':initialize();return
 verify('stage0_lock.json')
 if stage=='wire':put('wiring.json',[wire(r) for r in roots('wire')])
 if stage=='census':put('census.json',gather(census,roots('census')))
 if stage=='short':train(True)
 if stage=='probe':put('probe.json',gather(local_probe,roots('probe')))
 if stage in ('timed','formal'):
  from audit466 import gate
  assert gate()['pass'],'Stage 0 no-go'
 if stage=='timed':
  train(False);put('lock.json',dict(files={f:sha(f) for f in CORE+['stage0_lock.json','wiring.json','census.json','probe.json','short_training.json','train_training.json','mid_ordinary.pt','mid_rfl.pt','train_rfl.pt','train_ordinary.pt']}))
 if stage=='formal':
  verify('lock.json')
  for s in ('mech','speed'):put(s+'_commit.json',gather(formal_comm,[(s,r) for r in roots(s)]))
  files={f:sha(f) for f in ('mech_commit.json','speed_commit.json','lock.json')};put('seal.json',dict(files=files));verify('seal.json');put('open.json',dict(seal=sha('seal.json')))
  for s in ('mech','speed'):put(s+'_grade.json',gather(formal_grade,rd(s+'_commit.json')))
if __name__=='__main__':main(sys.argv[1])

