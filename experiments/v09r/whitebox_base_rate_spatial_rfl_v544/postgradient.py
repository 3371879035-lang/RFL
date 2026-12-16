from history_lock import *
import torch as T,numpy as np,textwrap
from torch import nn
T.set_num_threads(2)
source=(here/'train544.py').read_text()
assert sha(here/'train544.py')==json.load(open('LOCK.json'))['train544.py']
def part(a,b):return textwrap.dedent(source[source.index(a):source.index(b,source.index(a))])
X=39;F=86;S=37;K=8
exec(part(' class Model',' model=Model()'))
prep=part(' if arm==\'s\':\n  # Only',' visits=T.zeros')
loss_fn=part('  label=y[ix','  opt.zero_grad()')
out={};spectra={};dev=here/'dev'
def cos(a,b):return float(T.cosine_similarity(a,b,dim=0))
for rep in range(3):
 for arm in 'rsdx':
  tag=str(rep)+arm
  ws=np.load(dev/f'{tag}2.npz')
  model=Model();model.load_state_dict({k:T.from_numpy(v) for k,v in ws.items()})
  spectra[tag]={k:dict(sv=np.linalg.svd(v,compute_uv=False).tolist(),norm=float(np.linalg.norm(v)),rows=np.linalg.norm(v,axis=1).tolist()) if v.ndim==2 else v.tolist() for k,v in ws.items()}
  D=np.load(dev/f'{rep}r2.data.npz')
  x,h,y,m,px,ph,pm,proc,salience=[T.from_numpy(D[k]) for k in ('x','h','y','mask','px','ph','pm','absolute','salience')]
  if arm=='d':h[...,37:]=0;ph[...,37:]=0
  exec(prep)
  metrics=[]
  for ix in T.arange(len(x)).split(64):
   visits=T.zeros(4);exec(loss_fn)
   def avg(u):return ((u*a/n).sum(1)).mean()
   g={'escape':avg(loss[:,:,0]),'continuation':avg(loss[:,:,3]),'low_or_aux':avg(loss[:,:,7]),'basic':avg(basic),'total':obj}
   if arm!='s':g.update(relative=3*avg(rel),adv=(6 if arm=='r' or arm=='d' else 1)*((advantage*valid).sum(1)/valid.sum(1).clamp_min(1)).mean(),contrast=2*contrast(full-y0)+4*contrast(pair),pair=4*contrast(pair))
   if arm in 'rd':g.update(rescue=avg(loss[:,:,6]),damage=avg(loss[:,:,12]),shrink=6*((jump.square()*valid).sum(1)/valid.sum(1).clamp_min(1)).mean())
   params=list(model.parameters())[:-2]
   grads={k:T.cat([e.flatten() for e in T.autograd.grad(v,params,retain_graph=True)]).detach() for k,v in g.items()}
   met={k:float(e.norm()) for k,e in grads.items()}
   for i,e in grads.items():
    for j in ['escape','continuation','basic','total','pair']:
     if j in grads:met[i+'_'+j]=cos(e,grads[j])
   grad=T.autograd.grad(obj,params,retain_graph=True)
   met['state_col']=float(grad[0][:,32].norm());met['token_col']=float(grad[2][:,32].norm())
   met['hist_count']=float(grad[0][:,29:32].norm())
   metrics.append(met)
  out[tag]={k:float(np.mean([v[k] for v in metrics])) for k in met}
Path('postgradient.json').write_text(json.dumps(dict(gradient=out,spectra=spectra),indent=1))
