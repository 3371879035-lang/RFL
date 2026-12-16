from train546 import *
import exclusive as e
from est546 import estimate_rank,estimate_memory
def init_post(path,phase):
 global models,config
 models={a:[weights(Path(path)/f'{j}{a}2.npz') for j in range(3)] for a in ARMS}
 config=rd(Path(path)/'calibration.json') if phase else {}
 if phase:
  for a in ARMS:config[a]['rank']=rd(Path(path)/'rank.json')[a]
def rank_data(job):
 base,i,arm=job;r=root(base,17,i,True);c=W.context(r);o=W.incumbent(c);w=models[arm]
 if i%2:
  h,q,_,_=block(c,0,o,[],0,arm,w)
  c=W.context(r,0,shifts(r,2,i)[1]);b=1
  h=(h+[packet(q,play(c,10000,q),1)])[-L:]
 else:
  b=0;h=[packet(o,play(c,0,o),0)]
  Q=proposals(h)[0]
  x,t=inputs(h,Q,arm,0)
  u=np.mean([net(z,x,t)[:,3] for z in w],axis=0)
  q=Q[1+int(u[1:].argmax())] if len(Q)>1 else o
  h.append(packet(q,play(c,1,q),0))
 Q=proposals(h)[0]
 p=predict(w,arm,h,Q,b);z=e.descriptor(p,*inputs(h,Q,arm,b))
 # Identical 8 slots of simulator calls for all arms. Never create labels for padding.
 y=np.array([[W.roll(c,40000+j,u)['y'][2] for j in range(12)] for u in Q+[q]*(K-len(Q))])[:len(Q)]
 raw=valueof(p,arm).copy();raw[0]=0
 return z,y,raw
def pack(rows):
 n=np.array([len(z[1]) for z in rows])
 arrays=[np.concatenate([r[0][j] for r in rows]) for j in (0,1)]
 return dict(n=n,compact=arrays[0],geo=arrays[1],Y=np.concatenate([r[1] for r in rows]),raw=np.concatenate([r[2] for r in rows]))
def generate(path,base,phase):
 from collections import defaultdict
 rows=defaultdict(list);tag='memory' if phase else 'rank'
 with Pool(11,initializer=init_post,initargs=(path,phase)) as pool:
  jobs=[(base,i,a) for i in range(2048) for a in ARMS]
  for j,v in enumerate(pool.map(memory_data if phase else rank_data,jobs,chunksize=3)):
   rows[jobs[j][2]].append(v)
   if (j+1)%2048==0:stamp(tag,j+1)
 result={}
 for a in ARMS:
  if phase:
   z=np.vstack(rows[a]);np.save(path/f'mem_{a}.npy',z);result[a]=estimate_memory(z)
  else:
   np.savez_compressed(path/f'rank_{a}.npz',**pack(rows[a]))
   result[a]=estimate_rank(rows[a],rd('recipe.json')['geo'],a)
 put(path/(tag+'.json'),result)
 stamp('decision',tag,[([r['mode'] for r in result[a]['rules']] if phase else result[a]['enabled']) for a in ARMS])
def view(w,arm,h,Q,b,final):
 nets,cfg=w
 p=enhanced(nets,arm,h,Q,b,cfg);j=int(nomination(p,final,arm))
 iv,verified=reversal(p,h,cfg)
 v=scores(p,j,h,Q,final,arm,cfg)
 k=j if v['profit']>0 and (arm not in 'rdmc' or not verified or iv>.5) else 0
 return k,p,dict(j=j,profit=v['profit'],raw=v['scores']['raw'],invalid=iv,verified=verified)
def comparison(w,arm,h,Q,b,final,left):
 local=[u for u in h if u[2]==b]
 M,p,m=view(w,arm,h,Q,b,final);O,v,o=view(w,arm,local,Q,b,final)
 z=[1.,(left or 0)/1024,len(h)/L,len(local)/L,M==0,O==0,M!=O,m['profit'],o['profit'],m['raw'],o['raw'],m['invalid'],m['verified'],h[-1][1]['n']/256,*h[-1][1]['y']]
 for pred in (p,v):
  z.extend([pred[0,0],pred[M,0],pred[O,0],pred[M,3],pred[O,3],valueof(pred,arm)[M]-valueof(pred,arm)[O]])
 for j in (M,O,0):
  past=[u[1]['y'][2] for u in h if u[2]!=b and u[0]==Q[j]]
  z.extend([len(past)/L,sum(past)/L,sum(past)/max(1,len(past))])
 return M,O,np.array(z,float),m,o,p
def decide(w,arm,h,Q,b,final,left):
 M,O,z,m,o,p=comparison(w,arm,h,Q,b,final,left)
 rule=w[1]['memory']['rules'][int(final)]
 y=z@rule['w'];g=float(y[0] if final else y[1:].mean())
 use=rule['mode']=='always' or (rule['mode']=='adaptive' and g>0)
 return Q[M if use else O],dict(M=M,O=O,m=m,o=o,z=z.tolist(),pred=y.tolist(),gain=g,use=use,mode=rule['mode'])
def memory_data(job):
 base,i,a=job;r=root(base,18,i,True);c=W.context(r);o=W.incumbent(c)
 w=models[a],config[a]
 h,q,_,_=block(c,0,o,[],0,a,w)
 c=W.context(r,0,shifts(r,2,i)[1])
 # Natural prefix of a second block, half carry-over, half reset.
 q=q if i%2 else W.incumbent(c)
 left=BUDGET;steps=0;sample=1+(i//4)%4
 for step in range(sample):
  v=play(c,10000+step,q,left);left-=v['n'];steps+=1
  h=(h+[packet(q,v,1)])[-L:];Q=proposals(h)[0]
  if step==sample-1 or left<512:break
  q=plain(w,a,h,Q,1)
 if len(Q)==1:Q=Q*2
 # Match both branches even if they nominate the same action.
 out=[]
 for final in (False,True):
  M,O,z,_,_,_=comparison(w,a,h,Q,1,final,left)
  def trials(j):
   action=Q[j]
   def Y(p,t):return sum(W.roll(c,t+u,p)['y'][2] for u in range(8))/8
   now=Y(action,30000)
   if final:return np.array([now,0.,0.,now])
   _,end,log,_=block(c,40000,action,h,1,a,w,steps=left)
   captures=sum(v[2]!=None and not v[2][2] for v in log)
   return np.array([now,float(log[0][2][2]),-captures*256/left,Y(end,50000)])
  d=trials(M)-trials(O)
  out.append(np.r_[i,int(final),M!=O,d,z])
 return np.array(out)
