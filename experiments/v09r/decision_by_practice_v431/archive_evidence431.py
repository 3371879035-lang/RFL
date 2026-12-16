"""Replay only the fixed four algebraic ridge fits on already bound historical vectors to recover support. No simulator, model write, refit choice, or holdout access."""
from fit431 import data,fold,fit_head,with_extra,pred,weights,P31,read,dump,sha
import numpy as np
def main():
 h=read(P31/'fit'/'model.json');md,x=data('D');ids,st,_,s,e,y0,y1=md.T;Y=(y0+y1)/16;G=s*Y;fo=fold(ids,4);v=np.zeros((len(md),2));w=weights(ids,st)
 for k in range(4):
  tr=fo!=k;te=~tr;assert not set(ids[tr]).intersection(ids[te])
  for j,xc in enumerate([x,with_extra(x,e)]):v[te,j]=s[te]*pred(fit_head(xc[tr],Y[tr],ids[tr],st[tr]),xc[te])
 act=(v>0).astype(int);change=act[:,1]-act[:,0];val=change*G;assert np.count_nonzero(val)==h['oof_nonzero_request_value']
 def row(m):
  return dict(rows=int(m.sum()),roots=len(np.unique(ids[m])),vote_differences=int(np.count_nonzero(change[m])),roots_vote_diff=len(np.unique(ids[m&(change!=0)])),usable_gain_rows=int(np.count_nonzero(val[m])),usable_gain_roots=len(np.unique(ids[m&(val!=0)])),gain_positive=int(np.sum(val[m]>0)),gain_negative=int(np.sum(val[m]<0)),third_score_distribution=[int(sum(m&(e==t))) for t in range(-2,3)],mean_out_of_fold_gain=float(np.average(val[m],weights=w[m])) if np.any(m) else None)
 out={name:row(m) for name,m in [('all',np.ones(len(md),bool)),('disputes',st==1),('sampled_agree',st==0)]}
 for k,z in [('D',md),('C',data('C')[0])]:
  out['population_'+k]={}
  for stratum in (0,1):
   r=z[z[:,1]==stratum];out['population_'+k][str(stratum)]=dict(rows=len(r),roots=len(np.unique(r[:,0])),nonzero_roots=len(np.unique(r[(r[:,-2]+r[:,-1])!=0,0])))
 out['direction_weighted_gain']=h['direction'];out['model_sha']=sha(P31/'fit'/'model.json');dump(P31/'fit'/'support.json',out);print(out)
if __name__=='__main__':main()
