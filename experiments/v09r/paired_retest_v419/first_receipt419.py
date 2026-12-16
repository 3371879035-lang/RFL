"""Why did changing the question after the first receipt not necessarily change the outcome?
Read frozen exam records; this is diagnostic, never used to decide the deployed arm."""
from report419 import *
def probe(rs):
 if not rs:return dict(n=0)
 n=len(rs);I=np.arange(n);S=np.asarray([r['picks']['pair'] for r in rs]);B=np.asarray([r['picks']['book'] for r in rs]);A=np.asarray([r['actions'] for r in rs]);R=np.asarray([r['route'] for r in rs]);g=np.asarray([r['gap'] for r in rs]);U=np.asarray([r['Yhalf'] for r in rs]).sum(1)/32;V=U[I[:,None,None],A];D=(V[:,:,1]-V[:,:,0]);truth=D.mean(1);a=A[I,:,S];b=A[I,:,B];v=U[I[:,None],a]-U[I[:,None],b];change=S!=B;can=(R[:,:,0,None]!=R).any((1,2))|(R[:,0,0]!=R[:,1,0]);aff=(a!=b);eff=v!=0;z=g[:,0]-g[:,-1];res=truth-g[:,-1];sq=float(np.mean(z*z));alignment=float(np.mean(z*res));mse_change=float(np.mean((truth-g[:,0])**2-(truth-g[:,-1])**2));assert abs(mse_change-(sq-2*alignment))<1.e-11 and not np.any(aff & (~can[:,None]))
 return dict(n=n,changed_questions=int(change.sum()),changed_without_any_possible_final_difference=int(np.sum(change & ~can)),different_final_primary=int(aff[:,0].sum()),different_final_on_any_of_four=int(aff.any(1).sum()),different_mean_on_any_of_four=int(eff.any(1).sum()),net_primary_sum=float(v[:,0].sum()),net_all_four_sum=float(v.mean(1).sum()),primary=nums(v[:,0]),best_primary=float(np.max(v[:,0])),worst_primary=float(np.min(v[:,0])),primary_sum_without_largest_absolute_observation=float(v[:,0].sum()-v[np.argmax(abs(v[:,0])),0]),delta_update_mean_square=sq,delta_update_times_actual_residual=alignment,live_minus_book_forecast_mse=mse_change)
if __name__=='__main__':
 o=P19/sys.argv[1];rr=getrows(o,read(o/'audit.json'));out={}
 for k,h in [('open',0),('supported',1)]:
  a=[r for r in rr if r['inc']==h];out[k]={z:probe([r for r in a if r['receipt'] in ids]) for z,ids in [('all',range(8)),('negative',(0,1)),('tie',(2,3,4,5)),('positive',(6,7))]}
 dump(o/'first_receipt.json',out);print('all open',out['open']['all'])

