"""A prefix statistic. No terminal outcome, goal, reference, judge, or other action is an input."""
import numpy as np
LAGS=(1,2,3);CHANNELS=8;F=24
def anchor(bs,vs):
 return next((t for t,(a,b) in enumerate(zip(bs,vs)) if a!=b),None)
def one(bt,bs,vt,vs,j):
 a=anchor(bs,vs);t=None if a is None else a+LAGS[j//CHANNELS];ch=1+j%CHANNELS
 if t is None or t>=min(len(bt),len(vt)):return dict(event=3,t=t,base=None,acted=None)
 b,v=int(bt[t][0][ch]),int(vt[t][0][ch]);return dict(event=1+int(v>b)-int(v<b),t=t,base=b,acted=v)
def all_reads(bt,bs,vt,vs):
 a=anchor(bs,vs);out=np.full((3,8),3,np.uint8)
 if a is not None:
  for i,k in enumerate(LAGS):
   t=a+k
   if t<min(len(bt),len(vt)):
    b=np.asarray(bt[t][0][1:9],dtype=int);v=np.asarray(vt[t][0][1:9],dtype=int);out[i]=1+(v>b).astype(int)-(v<b).astype(int)
 return out.ravel()
def tracepair(row):
 if row[2]=='episode':return row[9],row[10]
 if row[2]=='edit':return row[12],row[13]
 if row[2]=='whole':return row[10],row[11]
 raise ValueError(row[2])
