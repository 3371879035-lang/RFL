from dev467 import *
import sys
CORE=['native467.py','brain467.py','train467.py','trials467.py','dev467.py','run467.py','DEV.md','PROTOCOL.md','METHOD.md']
def verify(f):
 for path,h in rd(f)['files'].items():assert sha(path)==h,path
def locked(name,files,**kw):put(name,dict(ns=time.time_ns(),files={str(x):sha(x) for x in files},**kw))
def timed(k):
 z=rd(f'probe{k}.json');assert gate(z)==rd(f'gate{k}.json') and gate(z)['passed'];assert all(not rd(f'gate{i}.json')['passed'] for i in range(k))
 put('wiring.json',[wiring(r) for r in roots('wire')])
 hist=[p.name for p in D.iterdir() if p.name.startswith(('short','gate','probe','attempt','dev_trials'))]
 dependencies=set()
 for mod in tuple(sys.modules.values()):
  path=getattr(mod,'__file__',None)
  if path:
   f=Path(path).resolve()
   if D.parents[2] in f.parents and D not in f.parents and f.suffix=='.py' and f.is_file():dependencies.add(os.path.relpath(f,D))
 locked('pretrain.json',CORE+hist+['wiring.json']+sorted(dependencies),dev=k,splits={s:[z.start,z.stop-1] for s in SPLITS if (z:=roots(s))},budget_sec=1800)
 verify('pretrain.json');train('final',roots('train'),1800,prev=f'short{k}')
def work(arg):
 global NETS
 task,r=arg
 if task in ('ref','mech','speed') and 'NETS' not in globals():NETS=[loadnet('final_'+s+'.pt') for s in ('rfl','ordinary')]
 law=n.schedule(r,'s')[0]
 if task=='ref':
  v=run(spec(r,0,0,law),r);p=decide(NETS[0],'rfl',v)['pg'];return dict(root=r,initial=v['bit'],out=[run(spec(r,0,80+j,law),r,p)['bit'] for j in range(4)])
 if task=='mech':return dict(root=r,fold=fold(r,NETS[0]),transfer=transfer(r,NETS[0]))
 if task=='speed':return dict(root=r,arms=[live(r,z,k) for z,k in zip(NETS,('rfl','ordinary'))])
 x=DATA[r]
 if task=='mg':
  return dict(root=r,forecast=[run(spec(r,0,7000+j,law),r,absolute(x['fold']['pre']['first']['pg']),True)['bit'] for j in range(4)],arms=chain_grades(r,x['fold']),transfer=transfer_grades(r,x['transfer']))
 return dict(root=r,arms=[live_grades(r,arm) for arm in x['arms']])
def init_data(s):
 global DATA
 if s:DATA={x['root']:x for x in rd(s)}
def gather(task,rs,path=None):
 with ProcessPoolExecutor(max_workers=5,initializer=init_data,initargs=(path,)) as pool:return list(pool.map(work,[(task,r) for r in rs],chunksize=4))
def lock():
 verify('pretrain.json');v=rd('final_training.json');assert v['seconds']>=1800 and v['mid']['seconds']>=900
 ref=gather('ref',roots('prior'));put('reference.json',ref)
 locked('lock.json',['pretrain.json','audit467.py','final_training.json','reference.json']+[f'{ep}_{role}.pt' for ep in ('mid','final') for role in ('rfl','ordinary')])
def blind():
 verify('pretrain.json');verify('lock.json')
 for s in ('mech','speed'):put(s+'_decisions.json',gather(s,roots(s)))
 locked('seal.json',['lock.json','mech_decisions.json','speed_decisions.json']);verify('seal.json')
 locked('open.json',['seal.json'])
 for task,s in [('mg','mech'),('sg','speed')]:put(s+'_grades.json',gather(task,roots(s),s+'_decisions.json'))
 locked('finish.json',['open.json','mech_grades.json','speed_grades.json'])
if __name__=='__main__':
 if sys.argv[1]=='timed':timed(int(sys.argv[2]))
 elif sys.argv[1]=='lock':lock()
 elif sys.argv[1]=='blind':blind()

