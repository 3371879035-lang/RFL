from audit548 import *
def studyB():
 z=margin(pk('bt'));i,d,s,y,u,b,o=z.T
 l,h=js('margin.json')['rule']
 out=dict(pearson=np.corrcoef([s,d,u+b,y]).tolist(),fields=['sigma','gain','flips','net'])
 for name,k in [('fit',i%5!=4),('held',i%5==4)]:
  out[name]={}
  for tag,m in [('declined',(d>0)&(d<=h+l*s)),('accepted',d>h+l*s)]:
   t=k&m
   out[name][tag]=dict(predicted=24*d[t].sum(),rescue=u[t].sum(),broken=b[t].sum(),actual=ci(y[t]))
 return out
def studyA():
 tr=pk('at');out={}
 for task,a in js('gate.json').items():
  i,x,d,y=map(np.array,zip(*[(i,x,d,y) for i,(r,ls) in enumerate(tr) for k,x,d,y in ls if k==task]))
  p=x@a['w'];diff=y[:,0,0]-y[:,1,0] if task=='go' else y[:,1,1]-y[:,0,1]
  res={}
  for name,mask in [('all',i>=0),('vacancy',x[:,4]==0),('full',x[:,4]>0),('heuristic',(x[:,4]==0)|(x[:,11]>.5)),('learned',p>0),('extra',(p>0)&(x[:,4]>0)&(x[:,11]<=.5)),('skipped',(p<=0)&((x[:,4]==0)|(x[:,11]>.5)))]:
   res[name]=dict(n=mask.sum(),active=d[mask].sum(),nonzero=(diff[mask]!=0).sum(),net=diff[mask].sum(),actual_by_transition=[diff[mask&(i%2==v)].sum() for v in (0,1)])
  out[task]=res
 return out
if __name__=='__main__':
 for key,fn in [('trainB',studyB),('trainA',studyA)]:
  if not Path(key+'.json').exists():
   z=fn();Path(key+'.json').write_text(dump(z));print(dump(z))
