"""Read-only paired decompositions. No gate here and no environment or controller."""
from pathlib import Path
import numpy as np
import pickle,json
from scipy.stats import t

def load(f):return json.loads(Path(f).read_bytes())
def raw(f):return pickle.loads(Path(f).read_bytes())
def paired(x):
 x=np.asarray(x,float)
 n=x.size;d=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n) if n>=2 else np.nan
 return dict(n=n,total=x.sum(),mean=x.mean(),lo=x.mean()-d,hi=x.mean()+d,wtl=[int((np.sign(x)==u).sum()) for u in [1,0,-1]])
def chain(root,tag):
 plans=raw(root/(tag+'.cover'));grades=raw(root/(tag+'.cgrade'))
 out=[]
 for g,Y in zip(plans,grades,strict=True):
  if not Y:continue
  u=g['terminal'];x=u['raw']; menu=u['menu']
  score=1/(1+np.exp(-x.astype(float).clip(-30,30)))
  old=1+int(np.argmax(score[1:,5]-score[1:,6]))
  k=int(u['j']);f=int(u['pick']);idx=[old,k,f,u['accessible']['j'],u['accessible']['pick'],u['summary']]
  a=np.array([s['menu_bits'] for s in Y])
  assert (a[:,f]==[s['decisions']['pick'][-1]['bit'] for s in Y]).all()
  out.append((old!=k,k!=int(u['accessible']['j']),int(f!=0),a[:,[0,*idx]],u['delta'],g['receipt']['bit']))
 def calc(sub):
  d=np.array([s[3] for s in sub])
  base=d[:,:,0];win=base==3;res={}
  for j,label in enumerate(('raw','rank','final','shared_s_nom','shared_s_final','summary'),1):
   mat=np.zeros((4,4),int);np.add.at(mat,(base,d[:,:,j]),1)
   gain=((d[:,:,j]==3).astype(int)-win).sum(1)
   res[label]=dict(net=paired(gain/32),total=gain.sum(),matrix=mat,rescue=mat[:3,3].sum(),harm=mat[3,:3].sum())
  res['rank_minus_raw']=paired(((d[:,:,2]==3).astype(int)-(d[:,:,1]==3)).mean(1))
  res['prediction']=32*sum(s[4] for s in sub)
  return res
 return {k:calc(s) for k,s in [('all',out),('accepted',[x for x in out if x[2]]),('rejected',[x for x in out if not x[2]]),('changed',[x for x in out if x[0]]),('vs_s_diff',[x for x in out if x[1]]),('timely',[x for x in out if x[-1]==1]),('intact',[x for x in out if x[-1]==2])] if len(s)>=2}
def stream(root,tag):
 plans=raw(root/(tag+'.plan'));grades=raw(root/(tag+'.grade'))
 mat=[];reset=[]
 for g,z in zip(plans,grades,strict=True):
  Y=z[0];entries=[h['log'][0][1]['bit'] for h in g[0]['blocks']]
  m=np.zeros((4,4,4),int)
  for j,e in enumerate(entries):np.add.at(m[e if e<3 and e in entries[:j] else 3],(Y[1,j],Y[0,j]),1)
  mat.append(m)
  if tag=='stream':
   laws=np.r_[0,1+(np.diff(z[2])!=0)]
   delta=np.array([[v['loss']-u['loss'],int((Y[0,i]==3).sum())-int((Y[3,i]==3).sum())] for i,(u,v) in enumerate(zip(g[0]['blocks'],g[3]['blocks'],strict=True))])
   reset.append([delta[laws==k].sum(0) for k in range(3)])
 mat=np.array(mat);diff=mat.sum(3)-mat.sum(2)
 codes=np.diagonal(diff[:,:3,:3],axis1=1,axis2=2)
 def axes(a):
  return dict(dual=paired(a[:,3]),double_loss=paired(-a[:,0]),damage=paired(-a[:,0]-a[:,1]),late=paired(-a[:,0]-a[:,2]))
 res=dict(matrices=mat.sum(0),code_delta=codes.sum(0),rec=paired(-codes.sum(1)),repeat=axes(diff[:,:3].sum(1)),all=axes(diff.sum(1)))
 if reset:
  res['reset']={k:dict(failure=paired(v[:,0]),win=paired(v[:,1])) for k,v in zip(('initial','same','switch'),np.array(reset).transpose(1,0,2))}
 return res
def compute(root):
 r={}
 for tag in ['T','C']:
  if (root/(tag+'.finish')).exists():r[tag]=chain(root,tag)
 for tag in ['B','stream']:
  if (root/(('C' if tag=='stream' else tag)+'.finish')).exists():r[tag]=stream(root,tag)
 return r
if __name__=='__main__':
 x=compute(Path('dev'));s=json.dumps(x,default=lambda v:v.tolist(),indent=1,allow_nan=False)
 f=Path('exploratory532.json')
 if f.exists():assert load(f)==json.loads(s)
 else:f.open('x').write(s)
 print(list(x))
