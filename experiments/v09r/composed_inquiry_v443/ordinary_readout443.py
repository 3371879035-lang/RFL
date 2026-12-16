"""Final descriptive readout versus strong practice, from already frozen reader and paid curves; no fitting."""
from shadowfit443 import *
def main():
 d=loadz('blind',(*NAMES,'variants','O','table_v','code','rules','z','extra','hyp','actual_cf_codes'));rt=d['rt'];N=len(rt);u,iv,nc=np.unique(rt,return_inverse=True,return_counts=True);M=len(u);n=np.arange(N)[:,None,None];b=np.arange(2)[None,:,None];r=np.arange(2)[None,None,:];X=d['x'][...,3,:];Y=d['y'].mean(2);I=d['inc'][:,None,None];base=Y[n,b,I];w=1/nc[iv];idx=np.random.default_rng(44302631).integers(M,size=(2200,M));O=d['O'];valid=d['valid'];lk=rd(H/'fit'/'reader_shadow_lock.json')
 def stat(x):
  x=np.bincount(iv,weights=x.mean((1,2))*w);return [x.mean(),*np.quantile(x[idx].mean(1),[.025,.975])]
 def cmp(P):
  a=Y[n,b,P[...,0]]-base;c=Y[n,b,O[...,0]]-base;g=a-c;return dict(future=stat(g),steps=stat(P[...,1]-O[...,1]),area=stat(a*(1-P[...,1]/128)-c*(1-O[...,1]/128)),better_tied_worse=[int(v.sum()) for v in (g>0,g==0,g<0)])
 out={};subsets={}
 halves=[d['y'][:,:,j::2,:].mean(2) for j in (0,1)];op=np.ones((*valid.shape,4),bool)
 for y in halves:op &= y[:,:,None,:]>y[n,b,O[...,0]][...,None]
 def good(j):return np.take_along_axis(op,j[...,None],-1)[...,0]
 for k in ('whole','margin'):
  for typ,targ in (('global','global_model'),('context','selected')):
   key=k+'_'+typ;G=choose(X,lk['fit'][k][targ]);P=d['variants'][n,b,r,G];out[key]=cmp(P);T=d['table_v'][n,b,r,G];potential=(good(T[...,0])|good(T[...,1]))&valid;nom=good(P[...,2])&valid;kept=good(P[...,0])&valid;subsets[key]=dict(can_nominate=int(potential.sum()),actual_nominate=int(nom.sum()),kept_as_nominated=int((nom&kept).sum()),better_final_including_carry=int(kept.sum()))
 # First actual change for which the pair of signed observations would nominate different programs; not chosen using the evaluation score.
 Mask=d['variants'][...,1,:];x0,bb,rr=map(int,np.argwhere(valid&(T[...,0]!=T[...,1])&(P[...,0]!=Mask[...,0]))[0]);p=x0,bb,rr;cand=np.array([j for j in range(4) if j!=int(d['inc'][x0])]);A=P[p];Ma=Mask[p];i0=int(d['inc'][x0]);j=int(np.flatnonzero(cand==A[2])[0]);z=int(d['z'][p]);q=int(d['code'][p][0]);desc=descriptor(q,d['rules'][x0]);ex=dict(criterion='first valid pre-signed differing nominees whose retained context-margin action differs from paid mask, without conditioning on score',root=int(rt[x0]),branch=bb,rep=rr,carried=i0,edit_rules=d['rules'][x0],hypotheses=d['ab'][p],forecast_read1=d['hyp'][p],gamma=float(GAM[G[p]]),exam=desc,signed_nominations=T[p],actual_pair_bit=z,paired_fee=int(d['extra'][p]),actual_context=A,ordinary=O[p],same_paid_mask=Ma,net_in_actual_confirm=int(d['actual_cf_codes'][p][j]-2)*sg(i0,int(A[2])),holdout_effects=Y[x0,bb])
 outp=dict(vs_ordinary=out,opportunity_breakdown=subsets,example=ex,readout='descriptive paired count on same signed and billed field, no fitting');wr(H/'ordinary_readout.json',outp);print(enc(outp),flush=True)
if __name__=='__main__':main()
