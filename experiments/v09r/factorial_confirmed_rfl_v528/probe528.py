"""Frozen-terminal gradient probe. No optimizer, no selection; fresh train-side fixtures only."""
import ensemble527
from core527 import *
import scope527 as S
def stream(r):return simulate((r,'r',True,'full'))
if __name__=='__main__':
 check('pilot.lock');roots=read('pilot_roots.json')
 seal('g.lock',['pilot.lock','probe528.py'])
 entries=jobs(S.entry,roots['scope']);dump('S.pool',entries)
 seal('g.seal',['g.lock','S.pool'])
 put('g.open',dict(time=time.time(),seal=sha('g.seal')))
 scores=jobs(S.score_all,entries);dump('S.labels',scores)
 dump('S.data',[S.inputs(o,y) for o,y in zip(entries,scores) if y is not None])
 dump('fit0.pkl',jobs(stream,roots['gradient']))
 from train527 import Model,torch,data,scope_arrays,scope_bce,loss
 mats=data(0);scope=scope_arrays()
 report={'scope':len(scope[0]),'samples':len(mats[0]),'records':{}}
 for arm in 'rsd':
  for rep in range(3):
   model=Model();model.arm=arm;model.short=arm=='d';model.align=True
   z=load(arm)['members'][rep]
   model.load_state_dict({k:torch.tensor(z[k]) for k in model.state_dict()})
   rng=np.random.default_rng(903);rows=[]
   for step in range(32):
    idx=rng.integers(len(mats[0]),size=32)
    m,x,t,a,u=[v[idx] for v in mats]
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
    sc=.10*scope_bce(model,scope,rng)
    vec=[];col=[]
    for L in [general,sc]:
     v=torch.autograd.grad(L,tuple(model.parameters()))
     vec.append(torch.cat([u.flatten() for u in v[:-2]]))
     col.append(float(torch.cat([v[-2][15],v[-1][15:16]]).norm()))
    G=torch.stack(vec);n=G.norm(dim=1);W=G/n[:,None]
    rows.append([*n.tolist(),(W[0]@W[1]).item(),*col])
   report['records'][arm+str(rep+1)]=rows
   print(arm,rep+1,np.median(rows,axis=0))
 put('gradient.json',report)
 seal('g.finish',['g.open','S.data','S.labels','fit0.pkl','gradient.json'])
