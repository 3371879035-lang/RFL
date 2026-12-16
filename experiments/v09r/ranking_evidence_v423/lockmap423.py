from report423 import *
def one(r):
 c=r['card'];q=c['q'];base=c['base'];U=np.column_stack((np.zeros(6),np.asarray(c['Uh'])));high=lambda yy,legal:legal[np.argmax(yy[...,legal+1],axis=-1)];best=[];strict=True
 for a in (0,1):
  legal=np.array(sorted({-1,a,base}));best.append(high(U,legal));s=np.sort(U[:,legal+1],axis=1);strict=bool(strict and (s[:,-1]-s[:,-2]>1e-10).all())
 fixed_latent=len(set(np.concatenate(best)))==1;fixed=c['newlocks'][0]!=-9 and c['newlocks'][0]==c['newlocks'][1];old=c['oldlocks'][0]!=-9 and c['oldlocks'][0]==c['oldlocks'][1]
 if fixed_latent and strict:assert fixed
 F=np.column_stack((np.zeros(2),np.asarray(r['Yhalf'])/16));act=r['actions'][0]['new'];legal=np.array(sorted({-1,q,base}));wrong=F.mean(0)[act+1]<F.mean(0)[legal+1].max();H=ranks(F[:,1:]);ud=H@U;dec=high(ud,legal);direct=high(F,legal);real=F[[1,0],act+1];decoder=F[[1,0],dec+1];emp=F[[1,0],direct+1];rk=np.argsort(ORD,axis=1);rankbest=legal[rk[:,legal+1].argmin(1)];agr=float(np.asarray(c['pi'])@(rankbest==best[q]))
 return dict(old=old,new=fixed,rare=max(c['hv'],c['lv'])<=.05,unsolvable=fixed_latent and strict,coaligned=agr,wrong=wrong,act=act,decoder_gain=decoder-real,direct_gain=emp-real)
def agg(z):
 if not z:return dict(n=0)
 v=lambda k:np.array([r[k] for r in z]);u=v('unsolvable');f=v('new');bad=v('wrong')
 return dict(n=len(z),newlocked=int(f.sum()),latent_strictly_invariant=int(u.sum()),newlocked_but_not_latent_strictly_invariant=int((f&~u).sum()),inmenu_miss=int(bad.sum()),miss_with_locked=int((f&bad).sum()),miss_with_latent_strictly_invariant=int((u&bad).sum()),mean_semantic_agreement=float(v('coaligned').mean()),half_swap_rank_decoder=v('decoder_gain').mean(0).tolist(),half_swap_direct_values=v('direct_gain').mean(0).tolist())
if __name__=='__main__':
 o=P23/sys.argv[1];rr=allrows(o);out={}
 for i,k in enumerate(('open','supported')):
  z=[one(r) for r in rr if r['card']['inc']==i];out[k]={n:agg([r for r in z if f(r)]) for n,f in [('all',lambda r:True),('rare',lambda r:r['rare']),('old_locked',lambda r:r['old']),('rare_old_locked',lambda r:r['rare'] and r['old']),('rare_old_locked_new_locked',lambda r:r['rare'] and r['old'] and r['new'])]}
 dump(o/'lockmap.json',dict(complete=True,source=sha(o/'audit.json'),protocol=sha(P23/'WHERE_LOCKS.md'),result=out));print(out['open']['rare_old_locked'])
