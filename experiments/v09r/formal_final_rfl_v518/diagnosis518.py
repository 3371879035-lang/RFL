"""Exploratory post-stop arithmetic only: no simulator calls, no additional scoring."""
from audit518 import *
from collections import Counter,defaultdict

def family(a):
 src,j,l,u,d=a[0]
 return f'{src}->{d}:'+('all' if l==-100 and u==100 else f'x{j}[{l},{u}]')
def diff(v,w):return v['executed']!=w['executed']
def run():
 D=read('RESULTS.json')
 assert D['decision']=='STOP_T'
 tabs=defaultdict(list);detail=[]
 for x,b in zip(raw('T.cover'),raw('T.endgrade'),strict=True):
  if not b:continue
  r,d=[x['chains'][arm] for arm in 'rd']
  ar,ad=r['a'],d['a'];fr,fd=r['final'],d['final']
  er=int(diff(r['v'],d['v']))
  changed=sum(diff(cache[ar],cache[ad]) for _,cache in b)
  yy=np.array([[cache[q]['bit'] for q in [ar,ad,fr,fd]] for _,cache in b])
  y=(yy==3).astype(int)
  gap=y[:,0]-y[:,1];net=y[:,2]-y[:,3]
  rs=x['first'][0];i=rs.index(ad);p=r['first'];prob=1/(1+np.exp(-p.astype(float)))
  desc=dict(root=x['r'],a=ar,summary_a=ad,entry_exec_diff=er,future_exec_diff=changed,
    counts=y.sum(0),stage1=gap.sum(),stage2=(net-gap).sum(),final=net.sum(),rank=int((p>p[i]).sum()+1),
    col11_gap=float(prob.max()-prob[i]),entry=[r['v']['bit'],d['v']['bit']],disagree=(gap!=0).sum(),
    cross=np.bincount(4*yy[:,0]+yy[:,1],minlength=16).reshape(4,4),half=net.reshape(2,16).sum(1))
  detail.append(desc)
  for key in ('all','entry%d_future%d'%(er,changed>0),'partial'+str('pool' in r),'first:'+family(ar)+' vs '+family(ad)):
   tabs[key].append(desc)
 def report(S):
  return dict(n=len(S),**{k:np.sum([t[k] for t in S],axis=0) for k in ('counts','stage1','stage2','final','cross','disagree','half')},
   mean_col11_gap=np.mean([s['col11_gap'] for s in S]),median_rank=np.median([s['rank'] for s in S]))
 out={k:report(s) for k,s in tabs.items()}
 assert out['all']['stage1']==-93 and out['all']['final']==-13
 print('transition table A_RFL vs A_Summary:',out['all']['cross'])
 for k,s in sorted(out.items(),key=lambda z:-z[1]['n']):
  if s['n']>=3 or not k.startswith('first'):print(k,s['n'],s['stage1'],s['stage2'],s['final'],s['disagree'],s['half'],s['median_rank'])
 save('diagnosis.json',dict(exploratory=True,groups=out,details=detail))
if __name__=='__main__':run()
