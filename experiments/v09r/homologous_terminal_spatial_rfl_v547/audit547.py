"""Pilot decisions from committed data only. No simulator, learned policy or torch."""
import numpy as np,json,hashlib,pickle
from pathlib import Path
from scipy.special import expit
from scipy.optimize import nnls
from check import check
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def raw(f):return pickle.loads(Path(f+'.pkl').read_bytes())
def summarize(x):
 x=np.array(x);return dict(n=len(x),total=float(x.sum()),wtl=[int(sum(x>0)),int(sum(x==0)),int(sum(x<0))])
def project(z,p,model):
 n=len(p);z=z[0];a=[];b=[]
 for i in range(n):
  for j in range(i+1,n):
   d=z[i]-z[j];u=np.r_[1,abs(d),.5*(z[i]+z[j])]
   def v(k):
    x,y=model['heads'][k]
    return expit(u@x)*(2*expit(d@y)-1)
   value=v(0) if not i else (1-p[0,0])*v(1)-p[0,0]*v(2)
   a.append((np.eye(n)[i]-np.eye(n)[j])[1:]);b.append(value)
 return np.r_[0.,np.linalg.lstsq(a,b,rcond=None)[0]]
def B(suffix):
 rows=raw('bv'+suffix);model=read('bfit.json');beta=read('blend.json') if suffix else [1.,0.]
 g=[];seen=set()
 for z,y,p,r,Q in rows:
  assert Q[0]!=Q[1] and 2<=len(Q)<=8 and y.shape==(len(Q),24) and np.isin(y,[0,1]).all()
  assert r not in seen and 0<=r-(22210000000000000+(23 if suffix else 21)*10**9)<768
  seen.add(r)
  est=beta[0]*project(z,p,model)+beta[1]*(p[:,0]-p[0,0])
  old=(1-p[0,0])*p[:,6]-p[0,0]*p[:,12]
  vals=[r%2]
  for v in (old,est):
   j=int(np.argmax(v[1:]))+1;delta=y[j]-y[0]
   vals.extend([delta.sum(),delta.sum()*(v[j]>0),v[j]*24,(delta>0).sum(),(delta<0).sum(),j])
  g.append(vals)
 g=np.array(g);out={}
 for k,a in [('all',g),('seen',g[g[:,0]==1]),('held',g[g[:,0]==0])]:
  data={}
  for key,j in [('raw',1),('alt',7)]:
   q=a[a[:,j+2].argsort()][-int(len(a)/4):]
   d=a[:,j:j+5].sum(0)
   assert np.allclose(d[:3],read('B'+suffix+'.json')[k][key])
   data[key]=dict(total=d.tolist(),Q4=q[:,j:j+5].sum(0).tolist(),accepted=int(sum(a[:,j+2]>0)))
  data.update(n=len(a),diff=summarize(a[:,7]-a[:,1]),post=summarize(a[:,8]-a[:,2]),swaps=int(sum(a[:,6]!=a[:,12])))
  out[k]=data
 o=out['all']
 out['pass']=all(x>max(0,y) for x,y in zip(o['alt']['total'][:2],o['raw']['total'][:2]))
 return out
def A(suffix):
 rows=raw('av'+suffix);assert len(rows)==512
 fit=read('afit.json')['one']['w']
 out={}
 for i,a in enumerate(rows):
  assert a['r']==22210000000000000+(22 if suffix else 20)*10**9+i
  for k in ('clear','local','always','adaptive'):
   assert len(a[k]['caps'])==5 and min(a[k]['caps'])>=0
  if 'z' in a:
   assert a['local']['idx']==a['o'] and a['always']['idx']==a['m']
   k='always' if np.dot(a['z'],fit)>0 else 'local'
   assert a['adaptive']['idx']==a[k]['idx'] and a['adaptive']['gain']==a[k]['gain']
 for key,v in [('all',rows),('seen',rows[1::2]),('held',rows[::2])]:
  sub=[a for a in v if a['strict']]
  G=np.array([[a[k]['gain'] for k in ('local','always','adaptive')] for a in sub])
  L=np.array([[sum(a['clear']['caps'])-sum(a[k]['caps']) for k in ('local','always','adaptive')] for a in v])
  d=dict(n=len(v),strict=len(sub),saved=L.sum(0).tolist(),gain=G.sum(0).tolist(),clear=sum(sum(a['clear']['caps']) for a in v))
  for k in ('gain','saved'):assert d[k]==read('A'+suffix+'.json')[key][k]
  d['evidence']=[]
  for t in range(3):
   z=[a for a in sub if a.get('s')==t]
   d['evidence'].append(dict(n=len(z),disagree=sum(a['m']!=a['o'] for a in z),use=sum(a['m']!=a['o'] and a['adaptive']['idx']==a['m'] for a in z),gain=[sum(a[k]['gain'] for a in z) for k in ('local','always','adaptive')]))
  out[key]=d
 out['pass']=all(g[2]>max(0,*g[:2]) for g in (out['all']['saved'],out['all']['gain']))
 return out
if __name__=='__main__':
 for lock in ['QUICK_LOCK.json','REPAIR_LOCK.json']:
  for p,v in read(lock).items():assert sha(p)==v
 hist=check()
 assert hist==read('before.json')
 if Path('after.json').exists():assert read('after.json')==hist
 for k,n in [('at',2048),('at2',2048),('bt',810)]:assert len(raw(k))==n
 for k in ['one','end','go']:
  v=raw('at')
  st,d,x,y=map(np.array,zip(*(a[k] for a in v)))
  assert np.isin(st,[0,1,2]).all() and not y[d==0].any()
  assert x.shape[1]==(152 if k=='go' else 148)
  m=d.astype(bool);xx=x[m]
  assert np.allclose(np.linalg.solve(xx.T@xx+np.eye(x.shape[1])*4,xx.T@y[m].mean(1)),read('afit.json')[k]['w'])
 x=[];t=[];weights=[]
 for v in raw('at2'):
  n=sum(a[1] for a in v)
  for st,d,u,y in v:
   if d:x.append(u);t.append(y[1]);weights.append(1/n)
 x=np.array(x);wx=x*np.array(weights)[:,None]
 assert np.allclose(np.linalg.solve(wx.T@x+np.eye(x.shape[1])*4,wx.T@t),read('go2.json')['w'])
 for z,t,p,r,Q in raw('bt'):
  assert t.shape==(len(Q),24) and np.isin(t,[0,1]).all() and r%2==1
 assert len(set(q[3] for q in raw('bt')))==810
 res={}
 for s in ('','2'):
  for k,f in [('A',A),('B',B)]:
   r=res[k+s]=f(s);assert r['pass']==read(k+s+'.json')['pass']
 res['status']='ADVANCE' if all(res[k+'2']['pass'] for k in 'AB') else 'STOP_PILOT'
 if res['status']=='STOP_PILOT':assert not Path('dev').exists() and not Path('formal').exists()
 path=Path('RESULTS.json')
 if path.exists():assert read(path)==res
 else:path.open('x').write(json.dumps(res,indent=1,allow_nan=False))
 if Path('SHA256SUMS.txt').exists():
  for line in Path('SHA256SUMS.txt').read_text().splitlines():
   h,p=line.split('  ',1);assert h==sha(p)
 print('VERIFIED',res['status'],sha(path))
