import pilot as V
from pilot import *
def refit(rows):
 par=rd('margin.json')['rule'];l,t=par
 def record(a):
  j=a['j'];d=a['d'][j];s=a['reps'][:,j].std(ddof=1)
  return a['i'],int(a['y'][0].sum()-a['y'][j].sum()) if 0<d<=t+l*s else 0
 i,y=map(np.asarray,zip(*map(record,rows)))
 test=i%5==4;fold=i//5%4
 folds=[];oof=0
 for k in range(5):
  sub=test if k==4 else (fold==k)&~test
  z=y[~test&~sub];go=z.sum()>z.std(ddof=1)*np.sqrt(len(z))
  diff=int(y[sub].sum()) if go else 0
  folds.append(dict(n=int(sub.sum()),chosen=bool(go),net=diff,shadow=int(y[sub].sum())))
  if k<4:oof+=diff
 return dict(rule=par,folds=folds,enable=bool(go and oof>0 and diff>0),reserve=diff,oof=oof)
def tr(i):
 v=V.bcase((2*i+1,13))
 if v:
  v['i']=i
  assert v['r']==V.root(V.P,13,i,True) and v['r']%2==1
 return v
if __name__=='__main__':
 check()
 put('B2_LOCK.json',{k:digest(k) for k in ['B_LOCK.json','FIX.md','reB2.py','B_RECHECK.md','reB.py','FROZEN.json','bv.pkl','trainB.json']})
 with Pool(9,initializer=V.init) as p:
  rows=batch(p,'brt',tr,range(6144))
  put('reMargin.json',refit(rows));stamp(rd('reMargin.json'))
  put('B_CONFIRM.json',{k:digest(k) for k in ['B2_LOCK.json','reMargin.json','brt.pkl']})
  batch(p,'brv',V.bcase,[(i,32) for i in range(1024)])
