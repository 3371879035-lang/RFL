from geometry489 import geometry
from features489 import *
def seek(r):
 c=context(r);q=incumbent(c);v=roll(c,0,q,receipt=True);e=hazard(v);cost=v['n'];ans=dict(r=r,cost=cost,tries=[])
 if not e or v['y'][2]:return ans
 choices=candidates(v,q);rng=random.Random(r);bag=select_diverse(choices,6,rng)
 for j,a in enumerate(bag):
  z=roll(c,11+j,a,receipt=True);cost+=z['n'];ans['cost']=cost
  ok=not z['y'][2] and localtime(z,e)<0 and z['n']>e[0]+8 and divergence(z,[q])[0][0]>=0
  ans['tries'].append([a,z['n'],ok])
  if not ok:continue
  d=candidates(z,a)
  if not d:continue
  extra=select_diverse(d,64,rng);di=choices[a]
  row=dict(death=z['path'][-1],geo=geometry(z,extra,d).tolist(),a=a,event=e,ds=batchdesc(v,z,a,extra,d).tolist(),opts=extra,h=[encode(v,v,q),encode(v,z,a)],parent=desc(v,a,v,di))
  row['h'][1]['hit']=1;row['h'][1]['local']=0
  return dict(ans,obs=row)
 return ans
def grade(x):
 c=context(x['r']);q=incumbent(c);h=x['obs'];e=h['event'];a=h['a'];opts=h['opts'];danger=np.array(h['death']);Y=[];cost=0
 for t in range(201,217):
  O=roll(c,t,q,receipt=True);A=roll(c,t,a,receipt=True);cost+=O['n']+A['n'];i=localtime(O,e)
  fix=i>=0 and not O['y'][2] and not A['y'][2] and A['actions']!=O['actions'] and localtime(A,e)<0 and A['n']>i+8
  rows=[]
  for u in opts:
   B=roll(c,t,single_b(q,u));AB=roll(c,t,u,receipt=True);cost+=B['n']+AB['n']
   w=AB['y'][2];terminal=int(w and not B['y'][2] and not O['y'][2] and not A['y'][2])
   diff=lambda m,n:any(u0!=u1 for u0,u1 in zip(m['actions'],n['actions']))
   fire=int(diff(B,O));dual=int(diff(AB,A) and diff(AB,B));rescue=int(w and not A['y'][2] and not B['y'][2])
   strict=int(terminal and fix and fire and dual)
   rows.append([O['y'][2],A['y'][2],B['y'][2],w,int(fix),terminal,strict,int(not w and site_dist(AB['path'][-1],danger)<=5),AB['n'],int(localtime(AB,[0,*danger])>=0),fire,dual,rescue,int(diff(AB,A)),int(diff(AB,A) and localtime(AB,[0,*danger])<0)])
  Y.append(rows)
 h.update(y=Y,steps=cost,r=x['r']);return h
if __name__=='__main__':
 with ProcessPoolExecutor(12) as ex:
  trace=[];data=[]
  for lo in range(0,2048,128):
   for a in ex.map(seek,list(roots('supp'))[lo:lo+128]):
    trace.append({k:v for k,v in a.items() if k!='obs'})
    if 'obs' in a:data.append(a)
   print('supplement',len(trace),len(data),flush=True)
   if len(data)>=320:break
  put('screen.json',trace)
  data=list(ex.map(grade,data[:320]));put('supp.json',data);print(len(data),sum(z['steps'] for z in data))