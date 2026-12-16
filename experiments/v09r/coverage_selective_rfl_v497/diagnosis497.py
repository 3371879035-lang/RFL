"""Descriptive only: closed B and T records; no new environment calls."""
from audit497 import read,raw,sha,save
from collections import Counter
import numpy as np
g=read('RESULTS.json')
assert g['decision']=='STOP_B'
b=g['B']; ys=raw('B.grade');logs=raw('B.plan')
w=np.stack([(x==3).sum(2) for x,_ in ys])
assert w.shape==(256,4,8)
ok=w>=8
def firsthit(z):return next((j+1 for j in range(2,8) if min(z[j-2:j+1])),9)
first=np.apply_along_axis(firsthit,2,ok)
tm=84*np.minimum(8,first)
names=('rfl','strong','masked','direct')
assert list(tm.sum(0))==[b['arms'][n]['time'] for n in names]
def stats(ids):
 x=w[ids];hit=first[ids];z=tm[ids];money=(x>=8)
 kk=[]
 for i in range(4):
  run=money[:,i].astype(int)
  kk.append(dict(wins=int(x[:,i].sum()),pass_count=int(run.sum()),passes=run.sum(0),passed=(hit[:,i]<=8).sum(),first=[sum(hit[:,i]==j) for j in range(3,10)],time=z[:,i].mean(),nonoverlap=((run==1)&(np.c_[np.zeros(len(run)),run[:,:-1]]==0)&(np.c_[run[:,1:],np.zeros(len(run))]==0)).sum(),trios=(run[:,2:]*run[:,1:-1]*run[:,:-2]).sum()))
 a=x[:,0];u=x[:,1];diff=a-u
 reg={}
 for k,mask in [('below',(a<8)&(u<8)),('above',(a>=8)&(u>=8)),('gain',(a>=8)&(u<8)),('drop',(u>=8)&(a<8))]:
  reg[k]=[mask.sum(),diff[mask].sum()]
 d=z[:,1]-z[:,0]
 return dict(arms=kk,win_bins=reg,time_earlier=(d>0).sum(),later=(d<0).sum(),tie=(d==0).sum(),sum_earlier=d[d>0].sum(),sum_later=d[d<0].sum(),by_first=[84*(j-8)*((hit[:,1]==j).sum()-(hit[:,0]==j).sum()) for j in range(3,9)])
bids=[]
for i,gp in enumerate(logs):
 for j in range(8):
  h=gp[0]['blocks'][j];d=gp[3]['blocks'][j];pay=[t for t,v in enumerate(h['log']) if v[2]]
  assert len(pay) in (0,2)
  bids.append([len(pay)>0,pay[0] if pay else 0,d['loss']-h['loss'],w[i,0,j]-w[i,3,j]])
arr=np.array(bids)
tab={str(j):[int((arr[:,1]==j).sum()),*arr[arr[:,1]==j,2:].sum(0)] for j in np.unique(arr[:,1])}
axis=Counter()
for row in g['T']['coverage']['details']:axis[str((int(row['base']>0),int(row['cover']>0)))]+=1
gains={}
for arm in ('r','s'):
 z=g['T']['bills'][arm]['details']
 gains[arm]={}
 for k in (0,1):
  for c in (False,True):
   sub=[l for l in z if l['same']==k and l['combo']==c]
   gains[arm][str((k,c))]=[len(sub),sum(l['quoted'] for l in sub),sum(l['actual'] for l in sub),sum(l['late'] for l in sub)]
save('diagnosis.json',dict(result=sha('RESULTS.json'),order=names,all=stats(slice(None)),rate225=stats(slice(None,None,2)),rate400=stats(slice(1,None,2)),purchase_by_prior=tab,t_retention=dict(axis),t_same_combo=gains))
