from core527 import *
import scope527 as S
import shutil
def stream(r):
 return simulate((r,'base_r2',True,'full'))
if __name__=='__main__':
 from train527 import Model,torch,data,scope_arrays,scope_bce,anchored,loss,mixed
 import torch.nn.functional as F
 os.chdir('rep1');check('cv.finish');os.chdir('..')
 keys=read('roots.json')
 for a in 'rsd':shutil.copyfile('rep1/base_'+a+'2.npz','base_'+a+'2.npz')
 seal('gradient.lock',['gradient.py','train527.py','scope527.py','rep1/cv.finish','roots.json']+['base_'+a+'2.npz' for a in 'rsd'])
 dump('fit0.pkl',jobs(stream,keys['grad']))
 p=jobs(S.entry,keys['scope']);dump('S.pool',p)
 seal('S.seal',['gradient.lock','S.pool'])
 put('S.open',dict(time=time.time(),seal=sha('S.seal')))
 y=jobs(S.score_all,p);dump('S.labels',y)
 dump('S.data',[S.inputs(h,t) for h,t in zip(p,y) if t is not None])
 by={h['r']:h['o'] for h in raw('rep1/cv.history')}
 menus=raw('rep1/cv.plan');grades=raw('rep1/cv.grade')
 keep=[i for i,g in enumerate(menus) if g['arm']=='r']
 dump('mix.plan',[dict(menus[i],o=by[menus[i]['r']]) for i in keep])
 dump('mix.grade',[grades[i] for i in keep])
 batch=mixed();scope=scope_arrays();mats=data(0)
 report={}
 for arm in 'rsd':
  model=Model();model.arm=arm;model.align=True;model.measure=False;model.short=arm=='d'
  state=load('base_'+arm+'2');model.load_state_dict({k:torch.tensor(state[k]) for k in model.state_dict()})
  rng=np.random.default_rng(903);rows=[]
  for t0 in range(32):
   ix=rng.integers(len(mats[0]),size=32)
   m,x,t,a,u=[v[ix] for v in mats]
   model.measure=arm!='s'
   out,summ=model(m.flatten(0,1),x.flatten(0,1),True)
   logits=torch.cat([out.view(32,2,MAXQ,12),summ.view(32,2,MAXQ,12)[:,1:]],1)
   general=loss(logits,t,a,u,arm!='s',arm)
   if model.measure:
    last=(m[:,1,:,41]>0).sum(1)-1
    codes=m[torch.arange(len(m)),1,last,38:42]
    recall=((model.readout[1::2]-codes[:,None]).square()*u).sum()/(4*u.sum())
    general=general+.12*recall+(.5*(logits[:,2,:,2].sigmoid()-t[:,:,2]).square()*u[:,:,0]).sum()/u.sum()
   model.measure=False
   anc=anchored(model,batch,rng.integers(len(batch[0]),size=12),False)
   sc=.10*scope_bce(model,scope,rng)
   vec=[]
   for L in [general,anc,sc]:
    v=torch.autograd.grad(L,tuple(model.parameters()))
    vec.append(torch.cat([u.flatten() for u in v[:-2]]))
   G=torch.stack(vec);n=G.norm(dim=1);W=G/n[:,None]
   rows.append([*n.tolist(),(W[0]@W[1]).item(),(W[0]@W[2]).item(),(W[1]@W[2]).item()])
  a=np.array(rows);report[arm]=dict(rows=rows,median=np.median(a,axis=0),negative=(a[:,3:]<0).sum(0),mean=np.mean(a,axis=0))
  print(arm,report[arm]['median'])
 put('grad.json',report)
 seal('gradient.finish',['gradient.lock','S.data','S.seal','S.open','S.labels','grad.json','fit0.pkl','mix.plan','mix.grade'])

