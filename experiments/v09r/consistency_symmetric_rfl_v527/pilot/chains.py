"""Matched pilot; the only treatment is r private anchor_error. No old grades."""
import ensemble527 as E
from core527 import *
from onpolicy527 import propose,matched,prepare
from switch527 import nomination,decide
from post527 import actual
from end527 import score
import shutil
def proposal(item):
 g=prepare(item)
 if g['arm']=='r':
  out=head(load('off_r2'),g['m'],g['x'])
  g['arms']['off']=dict(out=out,q=g['q'],**nomination(out,g['q'],g['v']['bit']))
 return g
def propose_chain(r):
 z=native.schedule(r,'flow',1)[0];scene=task(r,0,11,z)
 o=play(scene);h=dict(r=r,o=o)
 if o['bit']!=0:return h
 Q=[(u,) for u in active(o)];h.update(chains={},opts=Q)
 for k in ['r','s','d','off']:
  s=State(0,[],k if k!='off' else 'off_r2')
  s.observe((),o,False)
  first=s.estimate(Q,s.left)[:,11];a=Q[first.argmax()]
  v=play(scene,a);s.observe(a,v,False)
  menu=s.menu();out=s.estimate(menu,s.left)
  local=s.chain_ready()
  if local:
   sel=decide(k,out,menu,v['bit']);f=menu[sel['pick']];nom=menu[sel['j']]
  else:
   sel={};f=s.choose()[0];nom=f
  h['chains'][k]=dict(a=a,v=v,first=first,menu=menu,out=out,sel=sel,partial=local,final=f)
  if k in ['r','off']:h['chains']['nom_'+k]=dict(a=a,v=v,partial=local,final=nom)
 x=h['chains']['r'];y=h['chains']['off']
 assert x['a']==y['a'] and x['menu']==y['menu'] and np.array_equal(x['first'],y['first'])
 if not x['partial']:assert x['final']==y['final']
 return h
def data(phase):
 cases=jobs(propose,[(r,phase) for r in read('roots.json')[phase]])
 dump(phase+'.history',cases)
 plans=jobs(proposal,matched(cases,phase))
 dump(phase+'.plan',plans)
 seal(phase+'.seal',['compare.lock',phase+'.history',phase+'.plan']+(['fit.npz'] if phase=='trial' else []))
 put(phase+'.open',dict(time=time.time(),seal=sha(phase+'.seal')))
 y=jobs(actual,plans);dump(phase+'.grade',y)
 seal(phase+'.finish',[phase+'.open',phase+'.grade'])
 return plans,y
if __name__=='__main__':
 from calibrate import compute
 files=['../PILOT.md','coverage.json','roots.json']+[f.name for f in Path('.').glob('*.py')]
 for k in E.REPS:
  os.chdir(k)
  for f in ['cv.lock','cv.fit','frozen.lock']:check(f)
  for a in 'rsd':shutil.copyfile(a+'2.npz',a+'.npz')
  os.chdir('..')
  files.extend(k+'/'+f for f in ('frozen.lock','r.npz','s.npz','d.npz','r2.npz','s2.npz','d2.npz','off_r2.npz'))
 seal('compare.lock',files)
 w=compute(*data('post'))
 np.savez('fit.npz',**w)
 a,d=compute(*data('trial'),w)
 put('selection.json',d);np.savez('post.npz',**a)
 print('selection',d,flush=True)
 pp=jobs(propose_chain,read('roots.json')['chain'])
 dump('chain.plan',pp)
 seal('chain.seal',['compare.lock','chain.plan','selection.json','post.npz','post.finish','trial.finish'])
 put('chain.open',dict(seal=sha('chain.seal'),time=time.time()))
 dump('chain.grade',jobs(score,pp))
 seal('chain.finish',['chain.open','chain.grade'])
