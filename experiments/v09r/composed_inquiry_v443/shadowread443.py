"""Saved trajectories only. Compare previously frozen readers on the exact same paid intervention."""
from shadowfit443 import *
def main():
 audit=rd(H/'blind'/'audit.json');lk=rd(H/'fit'/'reader_shadow_lock.json');assert lk['utc']<rd(H/'blind'/'done.json')['utc'];d=loadz('blind',(*NAMES,'variants','O','table_v','table_action_gap'));rt=d['rt'];root,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);N=len(rt);M=len(root);valid=d['valid'];sp=valid.shape;i=np.arange(N)[:,None,None];b=np.arange(2)[None,:,None];r=np.arange(2)[None,None,:];rs=np.random.default_rng(44302631);idx=rs.integers(M,size=(2200,M));weight=1./ct[iv]
 def stat(x,sel=1):
  den=np.broadcast_to(sel,sp);nu=np.bincount(iv,weights=(x*den).mean((1,2))*weight);de=np.bincount(iv,weights=den.mean((1,2))*weight)
  if not de.sum():return None
  mu=nu.sum()/de.sum();D=de[idx].sum(1);ok=D>0;return [mu,*np.quantile(nu[idx].sum(1)[ok]/D[ok],[.025,.975])]
 X=d['x'][...,3,:];Y=d['y'].mean(2);carry=Y[i,b,d['inc'][:,None,None]];LL=losses(d);readers={'mask':np.ones(sp,'i1')}
 for key,me in lk['fit'].items():
  readers[key+'_global']=choose(X,me['global_model']);readers[key+'_context']=choose(X,me['selected'])
 def replay(g):
  P=d['variants'][i,b,r,g];final,cost,nom,pre=np.moveaxis(P,-1,0);eff=Y[i,b,final]-carry;tbl=d['table_v'][i,b,r,g];return dict(final=final,cost=cost,nom=nom,pre=pre,eff=eff,area=eff*(1-cost/128.),whole=LL['whole'][i,b,r,g],margin=LL['margin'][i,b,r,g],switch=(tbl[...,0]!=tbl[...,1]),other_retain=(tbl[...,0]==tbl[...,1])&(d['table_action_gap'][i,b,r,g]>0))
 states={k:replay(g) for k,g in readers.items()};out={}
 for nm,k in readers.items():
  m=states[nm];out[nm]=dict(gamma_counts_eligible=np.bincount(k[valid],minlength=5),informative_reader_rate=stat((k!=1),valid),signed_distinct_nom=int((m['switch']&valid).sum()),only_confirmation_rule_changed=int((m['other_retain']&valid).sum()),blind_whole_NLL=stat(m['whole'],valid),blind_action_margin_MSE=stat(m['margin'],valid),area=stat(m['area']),future=stat(m['eff']),cost=stat(m['cost']))
 def cmp(a,b):
  u=states[a];v=states[b];dY=u['eff']-v['eff'];return dict(margin_MSE_reduction=stat(v['margin']-u['margin'],valid),terminal_NLL_reduction=stat(v['whole']-u['whole'],valid),n_nom_diff=int((u['nom']!=v['nom']).sum()),n_final_diff=int((u['final']!=v['final']).sum()),area=stat(u['area']-v['area']),future=stat(dY),cost=stat(u['cost']-v['cost']),future_help_equal_hurt=[int(m.sum()) for m in (dY>0,dY==0,dY<0)])
 comparing=[(a,'mask') for a in readers if a!='mask']+[('margin_context','margin_global'),('margin_context','whole_context')]
 result=dict(full_roots=M,visits=N*4,eligible=int(valid.sum()),practice_lock=dig(H/'fit'/'reader_shadow_lock.json'),lock_time=lk['utc'],field_end=rd(H/'blind'/'done.json')['utc'],gamma=GAM,arms=out,contrasts={a+'__'+b:cmp(a,b) for a,b in comparing},scope='offline replay of pre-signed tables and genuine field trials; no new online learner');wr(H/'reader_shadow.json',result);print(enc(result['contrasts']['margin_context__mask']),flush=True)
if __name__=='__main__':main()
