"""Frozen pilot. No scoring tapes until all menus and choices are sealed."""
import pilot as V
from pilot import *
P=23010000000000000
def init549():
 V.init('regate.json')
def terminal(h,b,task):
 loc=[v for v in h if v[2]==b];C=proposals(loc)[0]
 z=request(h,b,loc,C,0) if len(h)>len(loc) else None
 x=z[1] if z else None
 ok=bool(z and x@V.gate[task]['w']>0)
 return C,z[0] if ok else C,x,z[0][-1] if z else None
def view(hist,Q,b):
 if len(Q)==1:return (Q[0],Q[0],0.,0.,False)
 k,p,v=U.view(T.w,'r',hist,Q,b,True)
 return (Q[v['j']],Q[k],v['profit'],v['invalid'],v['verified'])
def once(c,M,q):
 h=(M+[packet(q,play(c,60000,q),1)])[-L:]
 C,D,x,cand=terminal(h,1,'one')
 views={tag:view(H,Q,1) for tag,H,Q in [('clear',h[-1:],C),('local',h[-1:],D),('history_only',h,C),('split',h,D)]}
 for k,mode in [('clear','clear'),('local','learn'),('split','plus')]:
  assert views[k][1]==act(h,1,0,'one',mode)
 return dict(C=C,D=D,x=x,cand=cand,views=views,first=h[-1][1]['y'],past=[z[0] for z in h[:-1]])
def practice(c,t,q,h,b,mode):
 left=1024;log=[]
 while left:
  v=play(c,t+len(log),q,left);left-=v['n'];log.append((q,v['n'],v['y']))
  if v['y']==None:break
  h=(h+[packet(q,v,b)])[-L:]
  if left:q=act(h,b,left,'go',mode)
 assert left==0
 return h,log
def mem(i):
 r=root(P,20,i);c,M,q=warm(r)
 a=dict(r=r,old=q,one=once(W.context(r,0,1),M,q))
 for name,mode in [('clear','clear'),('local','learn'),('always','plus')]:
  H=M;ls=[]
  for b in range(1,6):
   H,l=practice(c,10000*b,q,[] if name=='clear' else H,b,mode)
   ls.append(l)
  a[name]=ls
 return a
def flow(i):
 r=root(P,22,i);sh=shifts(r,8,i);row=dict(r=r,shifts=sh)
 for name,mode in [('clear','clear'),('local','learn'),('always','plus')]:
  H=[];ls=[]
  for b,s in enumerate(sh):
   c=W.context(r,0,s)
   H,l=practice(c,10000*b,W.incumbent(c),[] if name=='clear' else H,b,mode)
   C,D,x,cand=terminal(H,b,'end')
   loc=[v for v in H if v[2]==b]
   z=dict(log=l,C=C,D=D,x=x,cand=cand)
   if name=='local':
    z['local']=view(loc,D,b);z['split']=view(H,D,b)
   else:z[name]=view(H,D,b)
   ls.append(z)
  row[name]=ls
 return row
def hold(i):
 r=root(P,21,i);c=W.context(r);o=W.incumbent(c);h=[packet(o,play(c,0,o),0)]
 Q=proposals(h)[0]
 if len(Q)<2 or h[0][1]['y'][2]:return dict(r=r)
 x,l=inputs(h,Q,'r',0)
 scores=np.mean([net(z,x,l)[:,3] for z in T.w[0]],0)
 a=Q[1+int(scores[1:].argmax())]
 h.append(packet(a,play(c,1,a),0))
 if not state(h)[1]:return dict(r=r)
 Q=proposals(h)[0];assert Q[0]==a and len(Q)>1
 x=inputs(h,Q,'r',0);p=predict(T.w[0],'r',h,Q,0)
 desc=E.descriptor(p,*x)[0]
 d=V.combined(p,x);j=int(1+d[1:].argmax())
 return dict(r=r,Q=Q,d=d,p=p,desc=desc,j=j,o=o,practice=[(t[1]['n'],t[1]['y']) for t in h])
def grade(job):
 name,a=job;r=a['r'];c=W.context(r)
 if name=='hold':
  return dict(r=r,Y=[confirm(c,q,50000,24) for q in a.get('Q',[])])
 if name=='flow':
  out=dict(r=r)
  for m in ('clear','local','split','always'):
   out[m]=[confirm(W.context(r,0,a['shifts'][b]),z[m][1],1000000+100*b) for b,z in enumerate(a['local' if m=='split' else m])]
  return out
 dst=W.context(r,0,1);q=a['old']
 screen=[[sum(confirm(cc,q,t,8)) for cc in (c,dst)] for t in (1000000,1000100)]
 out=dict(r=r,screen=screen)
 if all(p>=4 and v<=2 for p,v in screen):
  one=a['one'];U=list(dict.fromkeys(one['C']+one['D']+([one['cand']] if one['cand'] else [])))
  out.update(Y={m:confirm(dst,m,1000200) for m in U},discover={m:confirm(dst,m,1000300) for m in U})
 return out
if __name__=='__main__':
 check()
 dev=old(546)/'dev'
 files=[*Path('.').glob('*.py'),Path('PILOT.md'),Path('before.json'),Path('policy546.dll'),Path('bfit.json'),Path('blend.json'),Path('regate.json')]
 files+=list(dev.glob('[012]r2.npz'))+[dev/(p+'.json') for p in ['calibration','memory','rank','heads'] if (dev/(p+'.json')).exists()]
 for k,v in rd(old(548)/'LOCK.json').items():
  if k not in ('before.json','PILOT.md','check.py'):assert digest(k)==v,k
 assert digest('regate.json')==rd(old(548)/'A_CONFIRM.json')['regate.json']
 put('LOCK.json',{str(p):digest(p) for p in files})
 with Pool(11,initializer=init549) as pool:
  rows={}
  for name,fn,n in [('hold',hold,2048),('mem',mem,512),('flow',flow,512)]:
   rows[name]=batch(pool,name,fn,range(n))
  put('COMMIT.json',{f:digest(f) for f in ['LOCK.json','hold.pkl','mem.pkl','flow.pkl']})
  stamp('sealed',digest('COMMIT.json'))
  for name,v in rows.items():batch(pool,name+'_scores',grade,[(name,a) for a in v])
 put('SCORES.json',{f:digest(f) for f in ['COMMIT.json','hold_scores.pkl','mem_scores.pkl','flow_scores.pkl']})
 stamp('scored')
