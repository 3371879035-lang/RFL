from pathlib import Path
import sys,os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
P5=Path(__file__).resolve().parent;S4=P5.parent/'practice_inquiry_v404';sys.path.insert(0,str(S4))
from native404 import sameC,V,Board,Agent,origin,codes,put,j,pk,save,np,PRE
from native_component403 import xrun
from value405 import *
def item(E,h,agent,default,bank,reader,memrule):
 a=E.start(h);ep,_,_,_=origin(E,h,agent,default);menu=codes(ep.menu);x=E.z['x'][h];es=bank.propose(x,a['g'],menu,a['legal'],4);st=Static(x,a['g'],menu,es,reader)
 rule=memrule[st.z['donor']] if st.z else None
 return st,ep,rule
def shoot(E,h,t,c,ep,k):
 if k<2 or not c.z:return E.play(h,t,ep.menu[c.b if k==0 else c.p])
 z=c.z;return xrun(E,h,t,ep,c.p,z['t'],z['a'],z['b'])

