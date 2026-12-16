"""Read only predictions and grades AFTER STOP_C. Descriptive, no policy or simulator."""
from audit525 import *
from power525 import endpoints
z=read('RESULTS.json');assert z['decision']=='STOP_C'
aux=endpoints(z['C'])[1]
seal=chain('C')
s=z['C']['stream']
records=raw('stream.plan');scores=raw('stream.grade')
def part(ix,condition):
 out=[]
 for i in ix:
  group=records[i];y,_,laws=scores[i]
  a,b=group[0]['blocks'],group[3]['blocks']
  use=[j for j in range(8) if condition(j,laws)]
  loss=sum(b[j]['loss']-a[j]['loss'] for j in use)
  win=int((y[0,use]==3).sum()-(y[3,use]==3).sum())
  diffs=sum(a[j]['plan']!=b[j]['plan'] for j in use)
  out.append([loss,win,len(use),diffs])
 m=np.array(out)
 return dict(n=len(ix),blocks=m[:,2].sum(),changed=m[:,3].sum(),failure=m[:,0].sum(),win=m[:,1].sum(),loss_ci=ci(m[:,0]),win_ci=ci(m[:,1]),wtl=[(np.sign(m[:,0])==k).sum() for k in [1,0,-1]])
def byrate(ids):
 return {k:part(ids,fn) for k,fn in [('all',lambda j,x:True),('initial',lambda j,x:j==0),('changed',lambda j,x:j and x[j]!=x[j-1]),('same',lambda j,x:j and x[j]==x[j-1])]}
d={name:byrate(ids) for name,ids in [('all',range(512)),('225',range(0,512,2)),('400',range(1,512,2))]}
for key,val in d.items():
 for k,m in val.items():print(key,k,*[m[i] for i in ['blocks','failure','win','changed']],round(m['loss_ci']['lo'],4),round(m['loss_ci']['hi'],4))
assert d['all']['all']['failure']==s['arms']['reset']['failure']-s['arms']['rfl']['failure']
del records,scores
def compare(tag):
 c=z['T']['coverage'] if tag=='T' else z['C']['chain']
 rows={v['root']:v for v in c['post']['rows']}
 old=np.load('post.npz')['r']
 data=[]
 for h in raw(tag+'.cover'):
  if h['r'] not in rows:continue
  r=rows[h['r']];t=h['terminal'];j=r['j']
  x=t['features'];l=float((old@np.r_[1.,x]).mean())
  k=['O','B','AB'][len(t['menu'][j])]
  rescue,harm=[int(round(32*u)) for u in r['obs'][:2]]
  data.append((k,r['p'][0]>r['p'][1],l>0,r['delta']>0,rescue,harm,r['strict']))
 a=np.array([v[1:] for v in data],int);g=a[:,3]-a[:,4]
 assert len(a)==len(rows) and a[:,2]@g==c['anchored']['gain']
 res={}
 for name in ['all','AB','B','O']:
  ix=np.array([name=='all' or v[0]==name for v in data])
  d={}
  for k,j in enumerate(('raw','legacy','typed')):
   y=a[ix,k];d[j]=dict(accept=y.sum(),rescue=y@a[ix,3],breaks=y@a[ix,4],net=y@g[ix],strict=y@(a[ix,5]>0))
  res[name]=dict(n=ix.sum(),**d)
  print(tag,name,ix.sum(),[d[j]['net'] for j in d])
 res['paired']={j:ci((a[:,2]-a[:,k])*g/32) for k,j in enumerate(('raw','legacy'))}
 print(res['all'],res['paired'])
 return res
result=dict(exploratory=aux,reset=d,T=compare('T'),C=compare('C'),hashes=seal)
save('postmortem.json',result)
