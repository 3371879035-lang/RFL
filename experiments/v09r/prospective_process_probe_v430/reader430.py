from source430 import *
from net430 import Net,choose_read,conditional_logs,apply_process
def world430(i,o):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=881143000000,blind=882143000000);cfg['seed']=43031729;S,lb,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i)
 return cfg,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def witnessed_probe(j,t,tar,b,ref,ask):
 E,r,ep=j.E,j.r,j.ep;h,bn,g=r['h'],r['bn'],r['g'];rules=[j.opts[a] for a in j.ps[tar]]
 if len(rules)==1:v=ev.xrun(E,h,t,ep,bn,*rules[0])
 else:v,_=combined(E,h,t,ep,bn,rules)
 def observe(f):return one(b['tr'],b['sub'],v['tr'],v['sub'],ask[f]['j'])
 code=paircode(b['bit'],v['bit'],uc(v['bit'],ref['bit'],g)-uc(b['bit'],ref['bit'],g))
 return int(v['sid']),int(code),{k:observe(k) for k in ('choice','random')}
def next_read(net,desc,d,z8,ask,measured,first,later,loc,scale):
 e,g,j,q,*_=desc;zs=np.flatnonzero(later.sum(0)>0);L=net.tables(e,g,q,d,z8,zs);v={};idx=ask['receipt_codes'].index(int(z8))
 for typ in ('choice','random'):
  m=measured[typ]['event'];f=ask[typ]['j'];pre=np.array(ask[typ]['at_each_z8'][idx]);ell=conditional_logs(pre,m);p8=apply_process(first['full'],loc.u[:,0],0.,ell,scale)
  # The last step recomputes from the original endpoint-only posterior; it does NOT multiply this p8 back in.
  ll=L[:,:,f,:];es=[conditional_logs(x,m).tolist() for x in ll];v[typ]=dict(j=f,m=m,logL8=ell.tolist(),p8=p8['p'],delta8=p8['change'],conditioned_z9=zs.tolist(),logL9=es)
 return v
def finish_read(out,early,z9,loc,scale):
 rs={}
 for typ,val in early.items():
  ell=np.array(val['logL9'][val['conditioned_z9'].index(z9)]);u=loc.u[:,0];p=out['r9']['full'];base=out['value'];m=val['m'];rs[typ]=apply_process(p,u,base,ell,scale);rs[typ]['logL9']=ell.tolist()
  if typ=='choice':rs['unscaled']=apply_process(p,u,base,ell,1.)
  if m==3:assert rs[typ]['keep']==out['full'] and rs[typ]['change']==0
 return rs
