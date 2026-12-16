from report422 import rows,read,dump,sha,P22,np,sys
def check(rs):
 if not rs:return {'n':0}
 out=[]
 for r in rs:
  c=r['card'];q=c['q'];v=r['obs'][0][q];b=r['bits'][0]['mine'][q];p=np.asarray(c['pm'])[q,:,v];m=np.asarray(c['post'])[q,:,v,:];blind=p@m/p.sum();seen=m[b]
  Y=np.asarray(r['Yhalf'])/16;A=r['actions'][0];legal=sorted({-1,c['base'],q});ix=np.array(legal)+1;acts=lambda u:legal[int(np.r_[0,u][ix].argmax())]
  pred0=np.r_[0,blind][ix];pred=np.r_[0,seen][ix];same=acts(blind)==A['sameq_mask_condition'];new=acts(seen)==A['new'];assert new
  signed=seen[q]-blind[q];M=Y.mean(0);se=lambda y:float((blind[q]-y[q])**2-(seen[q]-y[q])**2)
  y=np.r_[0,M][ix];g=np.sort(pred0)
  out.append((signed,se(M),se(Y[0]),se(Y[1]),np.mean((pred0-y)**2-(pred-y)**2),abs(signed),g[-1]-g[-2],float(y.max()-np.r_[0,M][A['sameq_mask_condition']+1]),float(y.max()-np.r_[0,M][A['new']+1]),A['new']!=A['sameq_mask_condition'],same,np.max(abs(pred0-pred)),float((pred0-y)@(pred0-y))/len(ix),float((pred-y)@(pred-y))/len(ix)))
 z=np.asarray(out);return dict(n=len(rs),marginalized_mask_decisions_reproduced=int(z[:,10].sum()),selected_future_mse_gain=float(z[:,1].mean()),selected_future_mse_gain_halves=z[:,2:4].mean(0).tolist(),eligible_actions_future_mse_gain=float(z[:,4].mean()),masked_eligible_action_mse=float(z[:,12].mean()),new_eligible_action_mse=float(z[:,13].mean()),mean_absolute_update_verified=float(z[:,5].mean()),update_q50_q90_q99=np.quantile(z[:,5],[.5,.9,.99]).tolist(),mean_max_eligible_update=float(z[:,11].mean()),median_prior_decision_gap=float(np.median(z[:,6])),action_changes=int(z[:,9].sum()),any_observable_headroom_within_menu=int((z[:,7]>0).sum()),mean_in_menu_hindsight_gap_masked=float(z[:,7].mean()),mean_in_menu_hindsight_gap_new=float(z[:,8].mean()))
if __name__=='__main__':
 o=P22/sys.argv[1];rr=rows(o);result={}
 for a,k in enumerate(('open','supported')):
  g=[r for r in rr if r['inc']==a];result[k]={'all':check(g),'joint_surprise':check([r for r in g if max(r['card']['h'],r['card']['l'])<=.05])}
 dump(o/'decision_check.json',dict(complete=True,source=sha(o/'audit.json'),criteria=sha(P22/'DECISION_CHECK.md'),result=result));print(result['open']['all'])
