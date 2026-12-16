"""Descriptive within-root changes; never consumed by training or gating."""
from audit508 import *
from collections import Counter
from scipy.stats import binomtest
r=read('cv.audit')
p=raw('cv.plan');g=raw('cv.grade');pred=raw('cv.pred')
row=0;axes=[];choice=[];paired=[]
for h,sc in zip(p,g,strict=True):
 if h['o']['bit']!=0:continue
 cond=[]
 for l,(u,b) in enumerate(zip(h['menus'],sc,strict=True)):
  a=u['a'][0];f=u['v']['bit']
  rec=dict(local=int(b is not None),double=int(f==3),still_bad=int(not f),heat=int(a[0]==3 and a[1]==0 and a[-1]==2),queue=int(a[0]==3 and a[1]==5 and a[-1]==2),covered=0,tapes=0)
  if b is not None:
   Y=b[0];hit=b[2];rec['covered']=int(hit.any());rec['tapes']=int(hit.any(1).sum())
   winner={}
   for k,z in pred.items():
    pr=z[row,1:];j=int((pr[:,0]-pr[:,1]).argmax())+1
    gain=int((Y[:,j]==3).sum()-(Y[:,0]==3).sum())
    winner[k]=(j,gain,int(j>=3 and j%2==1 and hit[:,j//2-1].any()))
   paired.append((l,winner))
   row+=1
  cond.append(rec)
 a,b,c=h['menus'];choice.append([a['a']!=c['a'],a['v']['submitted']!=c['v']['submitted']])
 axes.append(cond)
def effect(a,b):
 d=np.array(b)-a
 win=int((d>0).sum());loss=int((d<0).sum())
 return dict(interval=ci(d),net=int(d.sum()),win=win,loss=loss,p=binomtest(win,win+loss).pvalue if win+loss else 1.)
out=dict(failed=len(axes),first_diff=np.sum(choice,axis=0),source=sha('cv.audit'),release={},cv={})
for a,b in [(0,1),(1,2),(0,2)]:
 out['release'][str(a)+str(b)]={k:effect([x[a][k] for x in axes],[x[b][k] for x in axes]) for k in axes[0][0]}
for l in range(3):
 vals=[w for k,w in paired if k==l]
 for arm in ('s','r'):
  a,b=arm+'A',arm+'B'
  out['cv'][str(l)+arm]=dict(count=len(vals),disagree=sum(v[a][0]!=v[b][0] for v in vals),
      B_minus_A=effect([v[a][1] for v in vals],[v[b][1] for v in vals]),
      strict=effect([v[a][2] for v in vals],[v[b][2] for v in vals]))
save('paired.json',out)
print(r)
print(out['first_diff'],out['release']['01']['covered'],out['release']['02']['local'],out['cv']['0r'])
