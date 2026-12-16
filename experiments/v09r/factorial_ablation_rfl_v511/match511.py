"""Independent training calibration on reference first actions; different q* scored on common random numbers."""
from core511 import *
from switch511 import nomination
from post511 import actual,train
def fixed(g):
 if 'arms' not in g:return g
 g=dict(g);g['arms']=g['arms'].copy()
 st=State(0,[],'r2');st.observe((),g['o'],False);st.observe(g['a'],g['v'],False)
 Q=g['arms']['r']['q']
 for summ,key in [(False,'r'),(True,'r_summary')]:
  out=head(load('r2'),history(st.M,0),st.query(Q,st.left),summ)
  g['arms'][key]=dict(q=Q,out=out,**nomination(out,Q,g['v']['bit']))
 return g
if __name__=='__main__':
 seal('post.lock',['cv.fit','r2.npz','s2.npz','d2.npz','../post.seal','../match511.py','../post511.py'])
 rows=jobs(fixed,raw('../post.plan'));dump('post.plan',rows)
 seal('post.seal',['post.lock','post.plan'])
 put('post.open',dict(time=time.time(),seal=sha('post.seal')))
 y=jobs(actual,rows);dump('post.grade',y)
 train(rows,y)
 seal('post.finish',['post.open','post.grade','oof.pkl','post.npz'])
