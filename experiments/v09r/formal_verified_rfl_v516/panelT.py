"""Held-out no-purchase streams, transfer and chain. One common seal."""
from core516 import *
import panelA,end516
from ceiling516 import assess
from mix516 import menu
from switch516 import decide
def compete(s,pool,indices,summary=False):
 Q=menu(s,pool,indices)
 raw=head(load(s.name),history(s.M,s.j),s.query(Q,s.left),summary)
 val=raw[:,9].copy();val[0]=0;val[raw[:,2]<raw[0,2]]=-np.inf
 ref=int(val.argmax())
 return dict(menu=Q,raw=raw,ref=ref,**decide(s.name,raw,Q,s.last['bit'],summary))
def proposals(r):
 z=native.schedule(r,'flow',1)[0];ctx=task(r,0,11,z)
 o=play(ctx);s=State(0,[],'r');s.observe((),o,False)
 opts=[(a,) for a in active(o)];p=s.estimate(opts,s.left)[:,11]
 a=opts[p.argmax()];v=play(ctx,a);s.observe(a,v,False)
 pool=[a+(b,) for b in active(v)];w=s.estimate(pool,s.left)[:,11]
 indices=retrieve(s,pool) if v['bit'] in (1,2) else np.argsort(-w,kind='stable')[:7].tolist()
 final=compete(s,pool,indices)
 summary=compete(s,pool,indices,True)
 dm,dx=brief(history(s.M,0),s.query(final['menu'],s.left))
 out=head(load('d'),dm,dx)
 d=decide('d',out,final['menu'],v['bit'])
 final.update(summary=d['pick'],sx=summary['raw'],internal=summary,dx=out,sinfo=d,brief=(dm,dx))
 if s.chain_ready():
  # Archive pre-gate process view, never used to select programs.
  final['proc']=branch(load('r'),history(s.M,0),s.query(final['menu'],s.left)[:,:X])[0]
  other=State(0,[],'s')
  other.observe((),o,False);other.observe(a,v,False)
  w2=other.estimate(pool,other.left)[:,11];other_ids=retrieve(other,pool)
  old_ids=np.argsort(-w2,kind='stable')[:7].tolist()
  external=compete(other,pool,other_ids)
  final.update(topstrong=compete(other,pool,old_ids),old_ids=old_ids)
  shared=compete(other,pool,indices)
  assert other.menu()==external['menu'] and other.choose()==(external['menu'][external['pick']],False)
  final.update(reverse=compete(s,pool,other_ids),ordinary=external,accessible=shared,other_ids=other_ids,w2=w2)
  assert s.menu()==final['menu'] and s.choose()==(final['menu'][final['pick']],False)
 return dict(terminal=final,r=r,z=z,o=o,receipt=v,a=a,first=(opts,p),second=(pool,w),coverage=indices)
def cover(r):
 z=native.schedule(r,'flow',1)[0];o=play(task(r,0,11,z))
 if o['bit']!=0:return dict(r=r,o=o)
 h=proposals(r)
 assert h['o']==o
 h['chains']=end516.propose(h,task(r,0,11,z))
 return h
def scorecover(h):
 if h['o']['bit']!=0 or h['receipt']['bit'] not in (1,2):return []
 a=h['a'];rec=h['receipt']
 if not any(u!=v for u,v in zip(h['o']['executed'],rec['executed'])):return []
 cases=[(a[0],rec,[q[1] for q in h['second'][0]])]
 proof=assess(dict(r=h['r'],z=h['z'],o=h['o'],repairs=cases))
 u=h['terminal'];qs=u['menu']
 for t,fs in enumerate(proof,701):
  sp=task(h['r'],0,t,h['z'])
  fs['challenger']=play(sp,qs[u['j']])
  # Paired probability scores on the already submitted seven B/AB slots.
  fs['menu_bits']=[play(sp,q)['bit'] for q in qs]
  fs['decisions']={key:[play(sp,q) for q in ((),a,qs[u[key]][1:],qs[u[key]])] for key in ('pick','ref','summary')}
  fs['other_bits']=[play(sp,q)['bit'] for q in u['ordinary']['menu']]
  for key in ('ordinary','accessible','topstrong','reverse'):
   chosen=u[key]['menu'][u[key]['pick']]
   fs['decisions'][key]=[play(sp,q) for q in ((),a,chosen[1:],chosen)]
 return proof

def flow(r):
 return [simulate((r,name,False,'full')) for name in ('r','s')]
if __name__=='__main__':
 check('lockT.json')
 roots=read('roots.json')
 cv=jobs(cover,roots['cover_test']);dump('T.cover',cv)
 val=jobs(flow,roots['value_test']);dump('T.plan',val)
 tr=jobs(panelA.plan,roots['transferT']);dump('T.transfer',tr)
 seal('T.seal',['lockT.json','T.cover','T.plan','T.transfer'])
 put('T.open',dict(time=time.time(),seal=sha('T.seal')))
 dump('T.endgrade',jobs(end516.score,cv))
 dump('T.cgrade',jobs(scorecover,cv))
 dump('T.grade',jobs(panelA.grade,tr))
 seal('T.finish',['T.open','T.grade','T.cgrade','T.endgrade'])
