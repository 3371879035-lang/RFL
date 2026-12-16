"""Post-selection calibration; held-out training roots only."""
from core507 import *
from switch507 import nomination,changes,design
from ceiling507 import Graph,single
from mix507 import menu
def capture(r):
 z=native.schedule(r,'flow',1)[0];ctx=task(r,0,11,z)
 o=play(ctx);g=dict(r=r,o=o)
 if o['bit']!=0:return g
 s=State(0,[],'r2');s.observe((),o,False)
 opts=[(a,) for a in active(o)]
 a=opts[int(s.estimate(opts,s.left)[:,11].argmax())]
 v=play(ctx,a);g.update(a=a,v=v)
 if v['bit'] not in (1,2) or v['executed']==o['executed']:return g
 pool=[a+(b,) for b in active(v)]
 g['arms']={}
 for name in ['r','s']:
  st=State(0,[],name+'2')
  st.observe((),o,False);st.observe(a,v,False)
  Q=st.menu()
  assert Q==menu(st,pool,retrieve(st,pool))
  for summ in (False,True):
   out=head(load(st.name),history(st.M,0),st.query(Q,st.left),summ)
   g['arms'][name+('_summary' if summ else '')]=dict(q=Q,out=out,**nomination(out,Q,v['bit']))
 return g
def actual(g):
 if 'arms' not in g:return None
 r=g['r'];law=native.schedule(r,'flow',1)[0]
 # Common tape identifiers for the union of both arms' proposals; only nominated bids give fitting targets.
 q=list(dict.fromkeys([g['a']]+[s['q'][s['j']] for s in g['arms'].values()]))
 y=[];steps=0
 for t in range(801,833):
  graph=Graph(task(r,0,t,law))
  v=[single(graph,u) for u in q];steps+=sum(len(s[1]) for s in v)
  y.append([s[0] for s in v])
 return q,np.asarray(y,np.int8),steps
def fit(X,y):
 mu=X.mean(0);sd=X.std(0);sd[sd==0]=1
 Z=(X-mu)/sd
 w=np.linalg.solve(Z.T@Z+len(X)*.05*np.eye(X.shape[1]),Z.T@(y-y.mean()))/sd
 return np.r_[y.mean()-mu@w,w]
def revise(X,t):
 # RMS, no intercept: no process difference => no adjustment
 scale=np.sqrt((X**2).mean(0));scale[scale==0]=1
 Z=X/scale
 return np.linalg.solve(Z.T@Z+len(Z)*.05*np.eye(X.shape[1]),Z.T@t)/scale
def train(rows,lab):
 ans={};checkpoints={}
 for key in ('r','s'):
  data=[]
  for g,u in zip(rows,lab,strict=True):
   if u is None:continue
   q,y,_=u
   a=g['arms'][key];s=g['arms'][key+'_summary']
   ss=nomination(s['out'],s['q'],g['v']['bit'],a['j'])
   j=q.index(a['q'][a['j']]);k=q.index(s['q'][s['j']])
   ok=y==3
   res=(ok[:,j]&~ok[:,0]).mean();harm=(ok[:,0]&~ok[:,j]).mean()
   data.append((g['r']%4,s['features'],ss['features'],changes(a['features'],ss['features']),
                ok[:,k].mean()-ok[:,0].mean(),res,harm,a['j']==s['j']))
  fold,S,X,D,Y,res,harm,same=map(np.array,zip(*data))
  c=[];v=[];base=Y*0;actual=Y*0;pred=Y*0
  for k in range(4):
   train=fold!=k;w=fit(S[train],Y[train]);c.append(w)
   # Inner predictions on the three outer training folds only
   b=Y*0
   for l in range(4):
    if l==k:continue
    keep=train&(fold!=l);w0=fit(S[keep],Y[keep])
    b[fold==l]=X[fold==l]@w0[1:]+w0[0]
   correct=np.where(b>0,harm,res);damage=np.where(b>0,res,harm)
   ix=train&same
   coef=revise(design(D[ix],b[ix]),(correct-damage+abs(b))[ix]);v.append(coef)
   t=~train
   base[t]=X[t]@w[1:]+w[0];actual[t]=S[t]@w[1:]+w[0]
   pred[t]=design(D[t],base[t])@coef-abs(base[t])
  ans[key+'_summary']=np.stack(c);ans[key]=np.stack(v)
  checkpoints[key]=dict(base=base,rev=pred,summary=actual,same=same,
   correct=np.where(base>0,harm,res),damage=np.where(base>0,res,harm))
 np.savez('post.npz',**ans);dump('oof.pkl',checkpoints)
if __name__=='__main__':
 check('post.lock')
 rows=jobs(capture,read('roots.json')['post']);dump('post.plan',rows)
 seal('post.seal',['post.lock','post.plan'])
 put('post.open',dict(time=time.time(),seal=sha('post.seal')))
 y=jobs(actual,rows);dump('post.grade',y)
 train(rows,y)
 seal('post.finish',['post.open','post.grade','oof.pkl','post.npz'])
 print('post menus',sum(i is not None for i in y))
