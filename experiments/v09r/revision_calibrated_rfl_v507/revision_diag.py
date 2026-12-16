"""Paired retrospective counterfactual, never used to affect policy or gates."""
from audit507 import *
from verifyPost import rebuild
from collections import Counter
def calc():
 # v506 independent Full ridge on EXACTLY the v507 post-training nominations.
 q=[];y=[];fold=[]
 for r,g in zip(raw('post.plan'),raw('post.grade'),strict=True):
  if g is None:continue
  d=r['arms']['r'];k=g[0].index(d['q'][d['j']])
  t=(g[1]==3).astype(int)
  q.append(d['features']);fold.append(r['r']%4);y.append((t[:,k]-t[:,0]).mean())
 X,Y=np.array(q),np.array(y);fold=np.array(fold)
 w=np.mean([rebuild(X[fold!=i],Y[fold!=i]) for i in range(4)],0)
 out=[]
 for h,t in zip(raw('T.cover'),raw('T.cgrade'),strict=True):
  if not t:continue
  a=h['terminal'];j=a['j'];b=a['sinfo'];same=j==b['j'];chosen=a['pick']
  yy=np.array([v['menu_bits'] for v in t])
  wins=(yy==3).sum(0)
  base=j if a['base']>0 else 0
  if same:assert base==b['pick']
  prior=j if np.r_[1.,a['features']]@w>0 else 0
  nt=j if a['raw_gain']>0 else 0
  def compare(i,k):
   return [int(((yy[:,i]==3)&(yy[:,k]!=3)).sum()),int(((yy[:,k]==3)&(yy[:,i]!=3)).sum())]
  assert (chosen!=base)==(a['revision']>0)
  corr,damage=compare(chosen,base)
  out.append(dict(root=h['r'],same=same,edited=chosen!=base,from_accept=base>0,axis=h['receipt']['bit'],
   paid=0,forecast=a['revision']*32,correct=corr,harm=damage,old_diff=prior!=chosen,
   net=int(wins[chosen]-wins[0]),vs_summary=int(wins[chosen]-wins[b['pick']]),
   vs_prior=int(wins[chosen]-wins[prior]),vs_sign=int(wins[chosen]-wins[nt]),nomination=int(wins[base]-wins[b['pick']]),
   full=int(wins[chosen]),summary=int(wins[b['pick']]),base=int(wins[base]),prior=int(wins[prior]),A=int(wins[0]),raw=int(wins[nt])))
 def report(s):
  if not s:return dict(n=0)
  f={key:sum(v[key] for v in s) for key in ('correct','harm','net','vs_summary','vs_prior','vs_sign','nomination','full','base','summary','prior','A','raw','edited','old_diff')}
  f.update(n=len(s),predicted_edit=sum(v['forecast'] for v in s if v['edited']))
  if len(s)>1:f['old_effect']=ci([v['vs_prior']/32 for v in s])
  assert f['correct']-f['harm']+f['nomination']==f['vs_summary']
  return f
 return dict(inputs=[sha(k) for k in ('post.finish','T.finish')],rows=out,
  groups={k:report([v for v in out if fn(v)]) for k,fn in {
   'all':lambda v:True,'same':lambda v:v['same'],'different':lambda v:not v['same'],
   'veto':lambda v:v['edited'] and v['from_accept'],'adopt':lambda v:v['edited'] and not v['from_accept']}.items()})
if __name__=='__main__':
 assert Path('gateT.json').exists()
 v=calc();save('revision_diag.json',v)
 print(v['groups'])
