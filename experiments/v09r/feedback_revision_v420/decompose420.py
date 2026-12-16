from report420 import *
from actor420 import choose
def go(Z,kap):
 if not Z:return dict(n=0)
 n=len(Z);I=np.arange(n);cards=[r['card'] for r in Z];j=np.array([c['ask'] for c in cards]);obs=np.array([r['obs'] for r in Z]);ok=np.asarray([c['allowed'] for c in cards],bool);tar=np.asarray([r['Yhalf'] for r in Z]).sum(1)/32@VAL;U=np.column_stack((np.zeros(n),tar));w=np.array([r['i'] for r in Z]);both=ok[I,1-j];nextcase=np.array([abs(DU[c['firstobs']])>0 and c['first']==c['ask'] for c in cards]) & (np.array([DU[c['firstobs']] for c in cards])*DU[obs[:,0]]<0)
 def readmode(m):
  p=np.array([v[m+'_p'] for v in cards]);c=np.array([v[m+'_c'] for v in cards]);pre=(p[:,:,None,None]*c).sum(1)@VAL;return pre,c[I[:,None],obs]@VAL-pre[:,None]
 old,do=readmode('old');new,dn=readmode('new')
 def observe(mu):
  ke=choose(mu,ok[:,None]);v=U[I[:,None],ke+1];return ke,v,-np.mean((mu-tar[:,None])**2,2)
 def decomposition(states,select):
  qs={key:vals for key,vals in states.items()};answer={}
  if not select.any():return dict(n=0)
  for what,at in [('future_effect',1),('negative_future_mean_mse',2)]:
   a,b,c,d=[qs[key][at][select] for key in ('00','10','01','11')];first=(b-a+d-c)/2;second=(c-a+d-b)/2;v=d-a;assert np.allclose(v,first+second);answer[what]=dict(total=float(v[:,0].mean()),first_axis=float(first[:,0].mean()),second_axis=float(second[:,0].mean()),interaction=float((d-b-c+a)[:,0].mean()),first_order_steps=[float((b-a)[:,0].mean()),float((d-b)[:,0].mean())],second_order_steps=[float((c-a)[:,0].mean()),float((d-c)[:,0].mean())],four=[float(v.mean()),float(first.mean()),float(second.mean())])
  answer['n']=int(select.sum());return answer
 pr={k:observe(mu[:,None]+d) for k,mu,d in [('00',old,do),('10',new,do),('01',old,dn),('11',new,dn)]}
 for key,m in [('00','old'),('10','newprior_olddelta'),('01','oldprior_newdelta'),('11','new')]:
  assert np.array_equal(pr[key][0],np.array([[x[m] for x in r['actions']] for r in Z]))
 only=np.zeros((n,1,2));only[I,0,j]=1.;rows={}
 for m,pre,delta in [('new',new,dn),('old',old,do)]:
  al={k:observe(pre[:,None]+delta*enabled) for k,enabled in [('00',0.),('10',only),('01',1-only),('11',1.)]};assert np.array_equal(al['11'][0],pr['11' if m=='new' else '00'][0]);oldm=(pre[I,1-j]-tar[I,1-j])**2;newm=(pre[I,1-j]+delta[I,0,1-j]-tar[I,1-j])**2;rows[m]=dict(all=decomposition(al,np.ones(n,bool)),other_legally_available=decomposition(al,both),mean_other_mse_improvement=float(np.mean(oldm-newm)),mean_other_mse_improvement_when_legal=float(np.mean((oldm-newm)[both])) if both.any() else None)
 return dict(n=n,prior_revision=decomposition(pr,np.ones(n,bool)),prior_revision_in_same_candidate_reversal=decomposition(pr,nextcase),own_vs_other=rows)
if __name__=='__main__':
 out=P20/sys.argv[1];s=read(out/'start.json');fit=P20/('wire_fit' if s['wire'] else 'fit1');k=read(fit/'exit.json')['conjugate']['kappa'];z=readrows(out);r={m:go([v for v in z if v['card']['inc']==h],k) for m,h in [('open',0),('supported',1)]};dump(out/'decomposition.json',r);print([(m,v['n'],v.get('prior_revision',{}).get('future_effect')) for m,v in r.items()])

