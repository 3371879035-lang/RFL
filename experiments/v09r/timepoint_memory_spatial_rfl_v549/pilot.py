import quick as T
from quick import *
P=22610000000000000
modes=('clear','heur','learn','plus')
def init(path=None):
 global readout,blend,gate
 T.init();readout=rd('bfit.json');blend=rd('blend.json')
 gate=rd(path) if path else None
def combined(p,x):
 return blend[0]*E.project(p,E.descriptor(p,*x),readout)+blend[1]*(p[:,0]-p[0,0])
def bcase(job):
 i,g=job;train=g==11;r=root(P,g,i,train)
 c=W.context(r);o=W.incumbent(c);h=[packet(o,play(c,0,o),0)]
 Q=proposals(h)[0]
 if len(Q)<2 or h[0][1]['y'][2]:return
 x,l=inputs(h,Q,'r',0)
 scores=np.mean([net(z,x,l)[:,3] for z in T.w[0]],0)
 a=Q[1+int(scores[1:].argmax())]
 h.append(packet(a,play(c,1,a),0))
 if not state(h)[1]:return
 Q=proposals(h)[0];assert Q[0]==a and len(Q)>1
 x=inputs(h,Q,'r',0);p=np.stack([predict([w],'r',h,Q,0) for w in T.w[0]])
 d=combined(p.mean(0),x);j=int(1+d[1:].argmax())
 reps=np.stack([combined(t,x) for t in p])
 y=np.array([confirm(c,q,50000,24) for q in Q],dtype=np.int8)
 assert np.isin(y,[0,1]).all()
 return dict(i=i,r=r,Q=Q,d=d,reps=reps,y=y,j=j,o=o)
def fitB(data):
 idx=np.array([a['i'] for a in data]);test=idx%5==4;fold=idx//5%4
 g=np.array([(a['d'][a['j']],a['reps'][:,a['j']].std(ddof=1),a['y'][a['j']].sum()-a['y'][0].sum()) for a in data])
 grid=np.array([(k,t/1000) for k in (0,.25,.5,1,2) for t in range(31)])
 mask=g[:,0,None]>g[:,1,None]*grid[:,0]+grid[:,1]
 diff=(mask.astype(int)-mask[:,:1])*g[:,2,None]
 def choose(m):
  v=diff[m];return int((v.sum(0)-v.std(0,ddof=1)*len(v)**.5).argmax())
 stats=[];oof=0
 for k in range(5):
  t=test if k==4 else (fold==k)&~test
  j=choose(~test&~t)
  net=int(diff[t,j].sum())
  if k<4:oof+=net
  stats.append(dict(n=int(t.sum()),rule=grid[j].tolist(),changed=int((mask[t,0]!=mask[t,j]).sum()),net=net,sign=int(g[t&mask[:,0],2].sum())))
 return dict(folds=stats,rule=grid[j].tolist(),oof=oof,reserve=net,enable=oof>0 and net>0)
def request(h,b,loc,C,left):
 past={}
 for q,v,t,*_ in h:
  if t!=b and q not in C:past.setdefault(q,[]).append(v)
 if not past:return
 score=lambda q:(1+sum(v['y'][2] for v in past[q]))/(2+len(past[q]))
 a=max(past,key=score);u=past[a];last=loc[-1][1];inc=C[0];out=C[-1]
 win=score(a);full=len(C)==K
 def desc(q):
  t,k=W.divergence(last,[q])[0]
  return np.array([q[:4]==inc[:4],q[4:]==inc[4:],q[6]>=0,q[9]>=0,
       t>=0,max(0,t)/256,(last['spatial'][t,13+k%8]/7 if t>=0 else 0)],float)
 x=np.r_[1.,left/1024,len(loc)/10,len(C)/8,full,last['n']/256,*last['y'],state(loc)[1],
   len(u)/10,win,np.mean([v['n'] for v in u])/256,u[-1]['y'][2],u[-1]['n']/256,
   win*last['y'][2],win*full,a[:4]==out[:4],desc(a),desc(out)*full]
 return C[:K-1]+[a],x,win>.5 or not full
def act(h,b,left,task,mode,collect=None,record=None):
 loc=[v for v in h if v[2]==b];C=proposals(loc)[0];Q=C;final=task!='go'
 if mode=='heur' and final:Q=proposals(h)[0]
 elif len(h)>len(loc) and (mode!='clear' or collect is not None):
  z=request(h,b,loc,C,left)
  if z:
   D,x,yes=z
   if collect is not None:collect.append((task,h,left,C,D,x))
   if (mode=='heur' and yes) or (mode in ('learn','plus') and x@gate[task]['w']>0):Q=D
 assert len(Q)<=8
 q=plain(T.w,'r',h if mode=='plus' else loc,Q,b,final)
 if record is not None and mode=='learn':
  other=plain(T.w,'r',h,Q,b,final) if len(h)>len(loc) else q
  record.append((task,Q!=C,q!=other,int(q!=C[0]),len(Q),other))
 return q
def run(c,t,q,h,b,mode,left=1024,collect=None,record=None):
 log=[];n=left
 while left:
  v=play(c,t+len(log),q,left);left-=v['n']
  if v['y']==None:break
  log.append(v['y']);h=(h+[packet(q,v,b)])[-L:]
  if left:q=act(h,b,left,'go',mode,collect,record)
 f=act(h,b,0,'end',mode,collect,record)
 return h,f,log
def cap(log):return sum(1-a[2] for a in log)
def atrain(i):
 r=root(P,10,i,True);c,H,q=warm(r);c=W.context(r,0,i%2)
 ks=[];h=(H+[packet(q,play(c,10000,q),1)])[-L:]
 act(h,1,0,'one','clear',ks)
 run(c,10000,q,H,1,'clear',collect=ks)
 ans=[]
 for task,h,n,C,D,x in ks:
  loc=[t for t in h if t[2]==1]
  a,d=[plain(T.w,'r',loc,Q,1,task!='go') for Q in (C,D)]
  assert C[0]==D[0] and C[:7]==D[:-1]
  def outcome(q):
   if task!='go':return [0,sum(confirm(c,q,31000 if task=='one' else 32000))]
   nc=win=0
   for u in range(2):
    _,f,l=run(c,40000+1000*u,q,h,1,'clear',n)
    nc+=cap(l);win+=sum(confirm(c,f,50000+10*u,4))
   return [nc,win]
  y=[outcome(q) for q in (a,d)] if a!=d else [[0,0],[0,0]]
  ans.append((task,x,a!=d,y))
 return r,ans
def fitA(rows):
 res={}
 for task in ('go','one','end'):
  data=[]
  for i,(r,ls) in enumerate(rows):
   sub=[v for v in ls if v[0]==task]
   for _,x,d,y in sub:data.append((i,x,d,1/len(sub),(y[0][0]-y[1][0])/2 if task=='go' else (y[1][1]-y[0][1])/16))
  i,x,d,w,y=map(np.array,zip(*data));hold=(i//2)%5==4
  def fit(m):
   a=x[m].T*w[m];return np.linalg.solve(a@x[m]+4*np.eye(x.shape[1]),a@y[m])
  v=x@fit(~hold)
  res[task]=dict(w=fit(i>=0).tolist(),n=len(y),diff=int(d.sum()),held=int(hold.sum()),held_diff=int(d[hold].sum()),all_gain=float(y[hold]@w[hold]),learn_gain=float(y[hold&(v>0)]@w[hold&(v>0)]))
 return res
def memory(job):
 i,g=job;r=root(P,g,i);c,M,q=warm(r);dst=W.context(r,0,1)
 scr=[[sum(confirm(cc,q,t,8)) for cc in (c,dst)] for t in (1000000,1000100)]
 oldy=confirm(dst,q,1000200)
 h=(M+[packet(q,play(dst,60000,q),1)])[-L:]
 row=dict(r=r,screen=scr,old=q,y=oldy)
 for mode in modes:
  H=M;caps=[];logs=[];rec=[]
  for b in range(1,6):
   H,_,l=run(c,10000*b,q,[] if mode=='clear' else H,b,mode,record=rec)
   caps.append(cap(l));logs.append(l)
  a=act(h,1,0,'one',mode,record=rec)
  row[mode]=dict(caps=caps,logs=logs,Q=a,y=confirm(dst,a,1000200),rec=rec)
  if mode=='learn':row['shadow']=confirm(dst,rec[-1][-1],1000200)
 return row
def stream(job):
 i,g=job;r=root(P,g,i);s=shifts(r,8,i);row=dict(r=r,shifts=s)
 for mode in modes:
  H=[];log=[]
  for b,u in enumerate(s):
   c=W.context(r,0,u)
   H,f,l=run(c,10000*b,W.incumbent(c),[] if mode=='clear' else H,b,mode)
   log.append((f,l,confirm(c,f,1000000+b*100)))
  row[mode]=log
 return row
def batch(pool,name,f,jobs):
 stamp(name,'start');rows=gather(pool,name,f,jobs);stamp(name,'done',len(rows));return rows
if __name__=='__main__':
 check()
 files=[*Path('.').glob('*.py'),Path('PILOT.md'),Path('before.json'),Path('policy546.dll'),Path('bfit.json'),Path('blend.json')]
 dev=old(546)/'dev';files+=list(dev.glob('[012]r2.npz'))+[dev/(p+'.json') for p in ['calibration','memory','rank','heads'] if (dev/(p+'.json')).exists()]
 put('LOCK.json',{str(p):digest(p) for p in files})
 with Pool(11,initializer=init) as p:
  bt=batch(p,'bt',bcase,[(i,11) for i in range(6144)])
  put('margin.json',fitB(bt));stamp(rd('margin.json'))
  at=batch(p,'at',atrain,range(3072))
  put('gate.json',fitA(at));stamp('admission fitted')
 put('FROZEN.json',{k:digest(k) for k in ('LOCK.json','margin.json','gate.json','bt.pkl','at.pkl')})
 with Pool(11,initializer=init,initargs=('gate.json',)) as p:
  batch(p,'bv',bcase,[(i,21) for i in range(1024)])
  batch(p,'av',memory,[(i,20) for i in range(512)])
  batch(p,'sv',stream,[(i,22) for i in range(256)])
