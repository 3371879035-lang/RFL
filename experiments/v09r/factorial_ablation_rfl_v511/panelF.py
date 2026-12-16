"""Training-only F. No evaluation of an unused program until all four policies submit."""
from core511 import *
import panelA, mix511
from switch511 import decide
NAMES=['00','10','11_gen','11_all']
def menuplan(r):
 g=mix511.build(r) # pre-shared warm checkpoint
 if not 'q' in g:return g
 m,x,Q=g['m'],g['x'],g['q']
 g['bids']={}
 for name in ['s','d']+NAMES:
  path=name if name in ('s','d') else 'r'
  v=head(weights(name),*(brief(m,x) if path=='d' else (m,x)))
  from switch511 import nomination
  a=nomination(v,Q,g['v']['bit'])
  b=coefs(name)
  d=float(np.mean(b[:,0]+b[:,1:]@a['features']))
  g['bids'][name]=dict(raw=v,delta=d,pick=a['j'] if d>0 else 0,**a)
 return g
def file(k,n):
 return str(D/k/n if k in NAMES[:-1] else D/n)
@functools.lru_cache(None)
def weights(k):
 return dict(np.load(file(k,(k if k in ('s','d') else 'r')+'.npz')))
@functools.lru_cache(None)
def coefs(k):
 return np.load(file(k,'post.npz'))[k if k in ('s','d') else 'r']
def general(r):
 g=panelA.plan(r)
 s=State(0,[],'r');s.observe((),g['H'],False)
 Q=g['Q'];x=s.query(Q,56);m=history(s.M,0)
 q=Q[g['a']];v=g['receipt']['Full']
 post=history(s.M+[(0,token(q,v,False))],0)
 newx=np.c_[x[:,:BASE],rel(Q,v),x[:,BASE:X]]
 g['factor']={k:[panelA.evalview(m,x,weights(k)),panelA.evalview(post,newx,weights(k))] for k in NAMES}
 for p,h in zip(g['factor']['11_all'],('Pre','Full')):assert np.array_equal(p,g['pred'][h])
 return g
def policy(r):
 # each process runs one condition; no mixing of history caches
 return simulate((r,'r',False,'full'))
def ordinary(r):
 return simulate((r,'s',False,'full'))
if __name__=='__main__':
 check('lockF.json');m=read('roots.json')
 p=jobs(general,m['F_general']);dump('F.general',p)
 c=jobs(menuplan,m['F_chain']);dump('F.menu',c)
 flows={'s':jobs(ordinary,m['F_flow'])}
 for name in NAMES:
  os.chdir(D/name if name!='11_all' else D)
  flows[name]=jobs(policy,m['F_flow'])
 os.chdir(D);dump('F.flow',flows)
 seal('F.seal',['lockF.json','F.general','F.menu','F.flow'])
 put('F.open',dict(time=time.time(),seal=sha('F.seal')))
 dump('F.labels',jobs(panelA.grade,p))
 dump('F.bits',jobs(mix511.measure,c))
 seal('F.finish',['F.open','F.labels','F.bits'])
