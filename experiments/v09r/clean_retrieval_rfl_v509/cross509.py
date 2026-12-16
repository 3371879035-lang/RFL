"""Independent training folds: three requested retrievals and historical strong coverage."""
from post509 import *
from mix509 import measure
from coverage509 import greedy
def plan(r):
 z=native.schedule(r,'flow',1)[0];ctx=task(r,0,11,z);o=play(ctx)
 if o['bit']:return (r,None)
 s=State(0,[],'r2');s.observe((),o,False)
 opts=[(a,) for a in active(o)];a=opts[s.estimate(opts,s.left)[:,11].argmax()]
 v=play(ctx,a)
 if v['bit'] not in (1,2) or v['executed']==o['executed']:return (r,None)
 s.observe(a,v,False);u=State(0,[],'s2');u.observe((),o,False);u.observe(a,v,False)
 pool=[a+(b,) for b in active(v)]
 scores={};cells={}
 for name,H in [('r',s),('s',u)]:
  w=H.estimate(pool,H.left)[:,11];scores[name]=w
  for mode,ix in [('cover',greedy(w,v,pool,table())),('top',np.argsort(-w,kind='stable')[:7].tolist())]:
   q=menu(s,pool,ix);g=dict(r=r,ix=ix,q=q)
   for col,M in [('r',s),('s',u)]:
    raw=head(load(M.name),history(M.M,0),M.query(q,M.left))
    g[col]=dict(raw=raw,**nomination(raw,q,v['bit']))
   cells[name+mode]=g
 return r,dict(cells=cells,o=o,v=v,pool=pool,scores=scores,a=a)
def grade(pair):
 r,h=pair
 return None if h is None else {k:measure(g) for k,g in h['cells'].items()}
def selection(data,grades):
 pairs=[(r,h,b) for (r,h),b in zip(data,grades,strict=True) if h]
 folds=np.array([r%4 for r,h,b in pairs]);result={};bets={}
 for k in pairs[0][1]['cells']:
  result[k]={}
  for col in 'rs':
   x=[];y=[];hits=[];tapes=[]
   for r,h,b in pairs:
    a=h['cells'][k][col];j=a['j'];x.append(a['features']);mat,_,st=b[k]
    y.append(((mat[:,j]==3).sum()-(mat[:,0]==3).sum())/32)
    n=int(st[:,j//2-1].sum()) if j>=3 and j%2 else 0
    hits.append(int(n>0));tapes.append(n)
   X=np.asarray(x);y=np.asarray(y);d=np.zeros(len(y))
   for f in range(4):
    ix=folds!=f;w=fit(X[ix],y[ix]);d[~ix]=w[0]+X[~ix]@w[1:]
   bets[k+col]=d;take=d>0
   result[k][col]=dict(net=int(y[take].sum()*32),strict=int(take@np.array(hits)),bands=int(take@np.array(tapes)),accepted=int(take.sum()))
 viable=[mode for mode in ('top','cover') if result['r'+mode]['r']['strict']>0]
 pick=max(viable,key=lambda mode:result['r'+mode]['r']['net']) if viable else None
 dump('cross.oof',bets)
 return dict(n=len(pairs),choice=pick,table=result)
if __name__=='__main__':
 check('cross.lock')
 data=jobs(plan,read('roots.json')['cross']);dump('cross.plan',data)
 seal('cross.seal',['cross.lock','cross.plan'])
 put('cross.open',dict(time=time.time(),seal=sha('cross.seal')))
 grades=jobs(grade,data);dump('cross.grade',grades)
 result=selection(data,grades);print(result,flush=True)
 put('retrieval.json',result)
 seal('cross.finish',['cross.open','cross.grade','cross.oof','retrieval.json'])
