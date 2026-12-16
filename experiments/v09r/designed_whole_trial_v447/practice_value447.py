"""Descriptive, offline only. Could this model tell when the extra whole trial would repay its time?"""
from report447 import read,Cluster
from field447 import ARMS
from world447 import ROOT,rd,wr,enc,np
def diagnostic(ph):
 d=read(ph,('rt','g','F','Y','d','action','price','p0','pA','pN','V','inc','sA'));s=Cluster(d['rt']);a=np.arange(len(d['rt']))[:,None];b=np.arange(2)[None,:];y=d['Y'].mean(2);get=lambda act:y[a,b,act];rows={}
 for k,lab in enumerate(('反馈','普通补练')):
  g=d['g'][...,k];F=d['F'][...,k];v0=get(F);j=ARMS.index('designed');n=ARMS.index('natural_once');o=ARMS.index('optional')
  def rate(t):
   cost=np.minimum(d['price'][...,k,t],128);return (cost*v0+(128-cost)*get(d['action'][...,k,t]))/128
  use=d['d'][...,k,o]>=0;both=(d['sA'][...,k,j]==0);delta=rate(j)-rate(n);tar=get(d['V'][...,k])-get(d['inc'][...,k]);p0,p1=[d[kk][...,k,j,:]@np.arange(-2,3) for kk in ('p0','pA')]
  for tag,subset in (('全部可试',g),('主动选择多试',g&use),('主动选择不多试',g&~use),('所选试验终局打平',g&both)):
   rows[lab+'/'+tag]=dict(visits=int(subset.sum()),roots=int(len(np.unique(np.broadcast_to(d['rt'][:,None],g.shape)[subset]))),realized_extra_vs_only_normal_area128_x1000=s.stat(1000*delta,subset),realized_extra_vs_only_normal_future_x1000=s.stat(1000*(get(d['action'][...,k,j])-get(d['action'][...,k,n])),subset),first_read_squared_error_reduction_x1000=s.stat(1000*((p0-tar)**2-(p1-tar)**2),subset),changed_since_prior_forecast=int((subset&((p0>0)!=(p1>0))).sum()))
 return rows
if __name__=='__main__':
 import sys
 ph=sys.argv[1];wr(ROOT/('value_'+ph+'.json'),diagnostic(ph))
