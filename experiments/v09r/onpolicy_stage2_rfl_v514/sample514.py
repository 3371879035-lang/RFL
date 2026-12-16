from core514 import *
def calibrate(r):
 data=[]
 for name in ('r2','s2','d2'):
  M=[];items=[]
  for j,z in enumerate(native.schedule(r,'flow',8,train_rate(r))):
   s=State(j,M,name);t=0
   while s.left:
    q,pay=s.choose();t+=1
    pred=float(s.estimate(s.menu(),s.left)[s.menu().index(q),2]) if s.log else None
    act((r,j,z),s,q,pay,t)
    if pred is not None and s.last and s.log[-1][1]['bit'] is not None:
     f=s.log[-2 if pay else -1][1]
     items.append((pred,int(f['bit']==3)))
   M=s.M
  data.append(items)
 return data
if __name__=='__main__':
 assert read('gateE.json')['passed'];check('training.lock')
 g=read('roots.json');k=int(sys.argv[1])
 if k<3:
  r=g['fit'][[0,256,640][k]:[256,640,1024][k]]
  data=jobs(simulate,[(i,None if k==0 else ('s' if i%2 else 'r')+str(k-1),True,'full') for i in r])
  dump('fit%d.pkl'%k,data)
 else:
  rows=jobs(calibrate,g['cal']);put('cal.json',rows)
  for i,n in enumerate(('r','s','d')):
   x,y=np.array([u for l in rows for u in l[i]]).T
   def ce(t):return np.mean(np.logaddexp(0,x/t)-x*y/t)
   T=min(np.arange(50,201)/100,key=ce)
   v=dict(load(n+'2'));v['temp']=np.float32(T)
   assert not Path(n+'.npz').exists()
   np.savez(n+'.npz',**v);print(n,len(x),T,ce(1),ce(T))
