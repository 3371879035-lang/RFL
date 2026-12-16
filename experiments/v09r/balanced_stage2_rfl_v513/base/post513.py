"""Post-selection calibration; held-out training roots only."""
from core513 import *
from switch513 import nomination
from ceiling513 import Graph,single
from mix513 import menu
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
 for name in ['r','s','d']:
  st=State(0,[],name+'2')
  st.observe((),o,False);st.observe(a,v,False)
  if name=='r':rmenu=st.menu()
  Q=rmenu if name=='d' else st.menu()
  if name!='d':assert Q==menu(st,pool,retrieve(st,pool))
  for summ in (False,True):
   if name=='d' and summ:continue
   m,x=history(st.M,0),st.query(Q,st.left)
   if name=='d':m,x=brief(m,x)
   out=head(load(st.name),m,x,summ)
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
def train(rows,lab,prefix=''):
 ans={};checkpoints={}
 for key in ['r','s','r_summary','s_summary','d']:
  data=[]
  for g,b in zip(rows,lab,strict=True):
   if b is None:continue
   sel=g['arms'][key];q,y,_=b
   j=q.index(sel['q'][sel['j']])
   data.append((g['r']%4,sel['features'],np.mean(y[:,j]==3)-np.mean(y[:,0]==3)))
  fold,X,t=map(np.array,zip(*data));oof=t*0
  co=[]
  for k in range(4):
   ix=fold!=k;w=fit(X[ix],t[ix]);co.append(w)
   oof[~ix]=X[~ix]@w[1:]+w[0]
  ans[key]=np.stack(co);checkpoints[key]=dict(oof=oof,y=t)
 np.savez(prefix+'post.npz',**ans);dump(prefix+'oof.pkl',checkpoints)
if __name__=='__main__':
 check('post.lock')
 rows=jobs(capture,read('roots.json')['post']);dump('post.plan',rows)
 seal('post.seal',['post.lock','post.plan'])
 put('post.open',dict(time=time.time(),seal=sha('post.seal')))
 y=jobs(actual,rows);dump('post.grade',y)
 train(rows,y)
 seal('post.finish',['post.open','post.grade','oof.pkl','post.npz'])
 print('post menus',sum(i is not None for i in y))
