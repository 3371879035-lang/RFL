from core517 import *
def summarize(v):return v['bit'],len(v['request']),len(v['hits'])
def evalview(m,x,w,summary=False):
 logits=head(w,m,x,summary)
 p=prob(logits[:,:9]);p[:,2]=prob(logits[:,2],w['temp'])
 return p.astype('d')
def att(w,m,x):
 a=relu(dense(relu(dense(m,w,'ev.0')),w,'ev.2'))
 b=relu(dense(relu(dense(x,w,'op.0')),w,'op.2'))
 k=np.split(dense(a,w,'kv'),2,axis=-1)[0]
 return ((dense(b,w,'query')@k.T)/12)[:,:2]
def plan(r):
 z=native.schedule(r,'flow',1)[0];s=State(0,[],'r')
 H=play(task(r,0,11,z));s.observe((),H,False)
 Q=s.menu();assert len(Q)>=4
 # Dedicated diagnostic slot: same intervention and menu in every read condition
 j=1+int(s.estimate(Q,s.left)[1:,10].argmax())
 q=Q[j];f=[i for i in range(1,len(Q)) if i!=j]
 x=s.query(Q,56);m=history(s.M,0);weights=load('r')
 pre=evalview(m,x,weights);other=load('s')
 preds=dict(Pre=pre,StrongPre=evalview(m,x,other));cost=0
 dw=load('d')
 preds['SummaryPre']=evalview(*brief(m,x),dw)
 rec={};attempts={}
 for arm in ('Full','Repeat','Mismatch'):
  for k in range(48):
   law=z if arm!='Mismatch' else (z+1+(k%2))%3
   t={'Full':20,'Repeat':100,'Mismatch':200}[arm]+k
   v=play(task(r,0,t,law),q);cost+=len(v['state'])
   if arm!='Mismatch' or summarize(v)==summarize(rec['Full']):
    rec[arm]=v;attempts[arm]=[k+1,law,t];break
  if arm not in rec:continue
  post=history(s.M+[(0,token(q,v,False))],0)
  newx=np.c_[x[:,:BASE],rel(Q,v),x[:,BASE:X]]
  preds[arm]=evalview(post,newx,weights)
  if arm=='Mismatch':
   assert np.array_equal(preds['Internal'],evalview(post,newx,weights,True))
   assert np.array_equal(preds['Summary'],evalview(*brief(post,newx),dw))
  if arm=='Full':
   candidate,gate=branch(weights,post,newx[:,:X])
   unshrunk=prob(candidate[:,:9]).astype('d')
   unshrunk[:,2]=prob(candidate[:,2],weights['temp'])
   preds['Raw']=unshrunk
   gatevalue=prob(gate[:,0]).astype('d')
   preds['StrongFull']=evalview(post,newx,other)
   mask=post.copy();mask[1,42:CUT]=0
   maskx=newx.copy();maskx[:,BASE:X]=0
   preds['Internal']=evalview(mask,maskx,weights,True)
   dm,dx=brief(post,newx)
   preds['Summary']=evalview(dm,dx,dw)
   review=dict(dm=dm,dx=dx,external=att(dw,dm,dx[:,:X]),internal=att(weights,mask,x[:,:X]))
   preds['StrongSummary']=evalview(mask,maskx,other,True)
   assert np.array_equal(preds['Internal'],evalview(post,newx,weights,True))
   preds['Sealed']=evalview(m,x,weights)
 row=dict(r=r,z=z,H=H,Q=Q,a=j,f=f,attempts=attempts,receipt=rec,pred=preds,
             review=review,gate=gatevalue,budget=len(H['state'])+len(rec['Full']['state']),diagnostic=cost-len(rec['Full']['state']))
 if Path('revision.npz').exists():
  from revision517 import submit
  row['decisions']=submit(row)
 return row
def grade(row):
 ys=[];steps=0
 for t in range(501,525):
  y,n=labels((row['r'],0,row['z']),row['Q'],t);steps+=n;ys.append(y)
 return np.array(ys),steps
if __name__=='__main__':
 check('lockA.json');assert read('gateT.json')['passed']
 rows=jobs(plan,read('roots.json')['A']);dump('A.plan',rows)
 seal('A.seal',['lockA.json','A.plan'])
 put('A.open',dict(time=time.time(),seal=sha('A.seal')))
 dump('A.grade',jobs(grade,rows))
 seal('A.finish',['A.open','A.grade'])
