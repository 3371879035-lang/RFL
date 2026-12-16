from train545 import *
import space545 as sp
from audit545 import loss,ci
import shutil
P=21410000000000000
out=Path('pilot')
names=[format(j,'04b') for j in range(16)]+['x','nogate']
def prep(tag):
 d=out/tag;d.mkdir()
 a='x' if tag=='x' else 'r'
 for k in range(2):shutil.copyfile(out/f'0r{k}.data.npz',d/f'0{a}{k}.data.npz')
 if a=='x':fit((d,0,0,a,P,'0000'))
 else:shutil.copyfile(out/'0r0.npz',d/'0r0.npz')
 return fit((d,0,1,a,P,tag if a=='r' else '0000'))
def init():
 global models,ref
 ref=[weights(out/'0r0.npz')]
 models={tag:[weights(out/tag/('0x1.npz' if tag=='x' else '0r1.npz'))] for tag in names[:-1]}
 models['nogate']=models['1101']
def evaluate_one(i):
 result=[]
 c=W.context(root(P,20,i));o=W.incumbent(c);h=[packet(o,play(c,0,o),0)]
 Q=proposals(h)[0]
 if len(Q)>=4:
  a=Q[1+net(ref[0],*inputs(h,Q,'r',0))[1:,3].argmax()]
  U=[q for q in Q if q not in (a,o)]
  post=h+[packet(a,play(c,1,a),0)]
  truth=np.array([sum(W.roll(c,10**6+t,q)['y'][2] for t in range(24)) for q in U])
 if i<192:
  m=root(P,21,i);mc=W.context(m);nc=W.context(m,0,1)
  sp.NO_GATE=False
  M,old,_,_=block(mc,0,W.incumbent(mc),[],0,'r',ref)
  def win(ctx,t,q,n):return sum(W.roll(ctx,10**6+t+k,q)['y'][2] for k in range(n))
  expired=all(win(mc,t,old,8)>=4 and win(nc,t,old,8)<=2 for t in [0,100])
  hh=(M+[packet(old,play(nc,60000,old),1)])[-L:]
  opts=proposals(hh)[0]
  if expired:ys={q:win(nc,200,q,16) for q in opts}
 for tag in names:
  w=models[tag];sp.NO_GATE=tag.startswith('0') or tag=='nogate'
  arm='x' if tag=='x' else 'r'
  stream=first=stable=third=product=kept=cleared=np.nan
  if len(Q)>=4:
   pre=predict(w,arm,h,U,0);full=predict(w,arm,post,U,0)
   first=truth[full[:,0].argmax()]-truth[pre[:,0].argmax()]
   product=truth[delta(full).argmax()]-truth[delta(pre).argmax()]
  if i<192:
   if expired:third=ys[choose(w,arm,hh,opts,1,True)]-ys[old]
   vals=[]
   for keep in (True,False):
    H=M;cap=0
    for b in range(1,6):
     H,q,tr,_=block(mc,b*10000,old,H if keep else [],b,arm,w)
     cap+=loss(tr)
    vals.append(cap)
   kept,cleared=vals;stable=cleared-kept
  if i<128:
   ss=root(P,22,i);H=[];stream=0
   for b,shift in enumerate(shifts(ss,8,i)):
    ctx=W.context(ss,0,shift)
    H,q,tr,_=block(ctx,b*10000,W.incumbent(ctx),H,b,arm,w)
    stream-=loss(tr)
  result.append([stream,first,stable,third,product,kept,cleared])
 return np.array(result)
def report(v):
 means=np.nanmean(v,0)
 effects={};bits=''
 for j in range(4):
  d=v[:,[k for k in range(16) if names[k][j]=='1']]-v[:,[k for k in range(16) if names[k][j]=='0']]
  g=np.mean(d,1)
  scale=means[:16,:4].std(0)
  s=float((np.nanmean(g[:,:4],0)/np.maximum(1.e-9,scale)).mean())
  effects['LVCR'[j]]=dict(score=s,ci=[ci(z[np.isfinite(z)]) for z in g.T])
  bits+=str(int(s>0 and sum(np.nanmean(g[:,:4],0)>0)>=2))
 return dict(bits=bits,fields=['negative_capture','full_pre','clear_keep','third','product_pre','keep','clear'],totals=dict(zip(names,np.nansum(v,0).tolist())),N=np.isfinite(v[:,0,:]).sum(0).tolist(),effects=effects)
if __name__=='__main__':
 out.mkdir()
 put(out/'lock.json',{f:digest(f) for f in ['PILOT.md','pilot.py','train545.py','space545.py','world545.py','policy545.dll','history_probe.py']})
 with Pool(11) as p:
  for k,rg in enumerate([range(256),range(256,640)]):
   rows=[]
   for r,a,rec,b in p.map(sample,[(str(out),0,k,i,'r',P) for i in rg],chunksize=3):rows.extend(rec)
   batchfile(out/f'0r{k}.data.npz',rows)
   stamp('common',k,len(rows))
   if not k:put(out/'warm.json',fit((out,0,0,'r',P,'1101')))
 with Pool(4) as p:
  put(out/'fits.json',list(p.map(prep,names[:-1])))
 stamp('fitted')
 with Pool(11,initializer=init) as p:
  v=[]
  for row in p.map(evaluate_one,range(256),chunksize=2):
   v.append(row)
   if len(v)%32==0:stamp('evaluating',len(v))
 v=np.stack(v);np.save(out/'paired.npy',v)
 res=report(v);put('recipe.json',res);stamp('selected',res['bits'])
