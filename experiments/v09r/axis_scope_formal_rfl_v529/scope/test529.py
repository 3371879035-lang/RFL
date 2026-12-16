from pathlib import Path
import sys,os
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'base'))
from core529 import *
import panelA,switch529,end529
from itertools import combinations
def activate(k):
 os.chdir(here/k)
 load.cache_clear();switch529.coeff.cache_clear();table.cache_clear()
def general(i):
 activate('base')
 h=panelA.plan(i)
 activate('pair')
 m=history([(0,token((),h['H'],False))],0)
 s=State(0,[],'r');s.observe((),h['H'],False)
 Q=s.menu();assert Q==h['Q']
 x=s.query(Q,56)
 h['other']={}
 for arm,key in zip('rsd',['Full','StrongFull','Summary']):
  def pred(u,y):return panelA.evalview(*(brief(u,y) if arm=='d' else (u,y)),load(arm))
  h['other'][key+'Pre']=pred(m,x)
  for t,v in h['receipt'].items():
   new=history(s.M+[(0,token(Q[h['a']],v,False))],0)
   qx=np.c_[x[:,:BASE],rel(Q,v),x[:,BASE:X]]
   h['other'][key+t]=pred(new,qx)
 return h
def propose(i):
 z=native.schedule(i,'flow',1)[0];sp=task(i,0,11,z);o=play(sp);h=dict(r=i,o=o,z=z)
 if o['bit']!=0:return h
 Q=[(a,) for a in active(o)];h.update(Q=Q,chains={})
 for k in ['base','pair']:
  activate(k)
  for a in 'rsd':
   st=State(0,[],a);st.observe((),o,False)
   first=st.estimate(Q,st.left)[:,11];q=Q[int(first.argmax())]
   v=play(sp,q);st.observe(q,v,False);menu=st.menu();out=st.estimate(menu,st.left)
   final,pay=st.choose();assert not pay
   rec=dict(a=q,v=v,first=first,menu=menu,raw=out,pick=menu.index(final),final=final)
   if st.chain_ready():rec.update(switch529.decide(a,out,menu,v['bit']))
   h['chains'][k+a]=rec
 pairs={}
 for j,((u,dim,l,h0,d),) in enumerate(Q):
  if (l,h0)!=(-100,100):pairs.setdefault((u,d),[]).append(j)
 ids=[]
 for g in pairs.values():
  q=sorted(set(j for k in ['baser','pairr'] for j in sorted(g,key=lambda j:-h['chains'][k]['first'][j])[:2]))
  if len(q)>1:ids.append(q)
 h['ids']=ids
 return h
def grade(h):
 y=end529.score(h)
 if not y:return y
 for t,c in y:
  sp=task(h['r'],0,t,h['z'])
  for ids in h['ids']:
   for j in ids:
    q=h['Q'][j]
    if q not in c:c[q]=play(sp,q)
 return y
if __name__=='__main__':
 for k in ['base','pair']:
  activate(k);check('terminal.lock');check('fork.lock');check('pilot.lock')
 os.chdir(here)
 seal('test.lock',['test529.py','checkScope529.py','../PILOT.md']+[k+'/'+f for k in ['base','pair'] for f in ['terminal.lock','fork.lock','pilot.lock','roots.json']])
 roots=read('base/roots.json')
 for tag,fn in [('Chain',propose),('Transfer',general)]:dump(tag+'.plan',jobs(fn,roots['pilot'+tag]))
 seal('test.seal',['test.lock','Chain.plan','Transfer.plan'])
 put('test.open',dict(time=time.time(),seal=sha('test.seal')))
 for tag,fn in [('Chain',grade),('Transfer',panelA.grade)]:dump(tag+'.grade',jobs(fn,raw(tag+'.plan')))
 seal('test.finish',['test.open','Chain.grade','Transfer.grade'])
