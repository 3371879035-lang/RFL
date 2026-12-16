from gather import *
def single(r):
 data=[]
 for name in ('r2','s2'):
  M=[];z=[]
  for j in range(8):
   s=State(context(r,j,int(j>=4)),M,name)
   while s.left:
    q,b=s.decision();a=float(s.forecast(s.menu(),s.left)[s.menu().index(q),2]) if s.n else None
    v=s.take(q,b,s.n+1)
    if v and a is not None:z.append([a,v['y'][2]])
   M=s.M
  data.append(z)
 return data
if __name__=='__main__':
 rows=pool(single,list(roots('cal')),12)
 put('cal.json',rows)
 for k,name in enumerate(['r','s']):
  a,b=np.array([v for row in rows for v in row[k]]).T
  def ce(t):return np.mean(np.logaddexp(0,a/t)-a/t*b)
  t=min(np.arange(50,201)/100,key=ce)
  w=load(name+'2').copy();w['temp']=np.float32(t)
  assert not Path(name+'.npz').exists()
  np.savez(name,**w);print(name,len(a),t,ce(1),ce(t))
