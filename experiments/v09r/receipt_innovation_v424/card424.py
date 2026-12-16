from source424 import *
import actor424 as model
def loadall():
 o=P24/'fit2';e=read(o/'exit.json')
 def get(a):
  f=o/a['file'];assert sha(f)==a['sha'];return dict(np.load(f))
 B,Y=archive()
 return B,Y,{'p':[get(v) for v in e['p']],**{n:get(w['selected']) for n,w in e['heads'].items()}},matched(),fitted(False)['mine'],models23(False)['rank']
def card(eqp,p,tok,x,inc):
 B,Y,ws,w0,wf,w3=eqp;z=incident(B,p,tok,x);old=forecast(z['mine'],z['A'],z['context'],w0);fr=forecast(z['mine'],z['A'],z['context'],wf);q,_,_=query(old,p['j'],z['base']);s=prep(B,Y,p,tok,x,inc,z['rule']);X,P0,H,Sg,M=prior_inputs(s,old);P=model.propensity(X,P0,ws['p']);v={k:model.after(X,P,H,Sg,M,ws[k],k) for k in ('full','typed','sign')};v['read8']=model.project(v['full'],P,'typed');v['read5']=model.project(v['full'],P,'sign');v['unread']=np.broadcast_to(M,v['full'].shape);v['matched']=old['mu'][:,:,D];v['frozen']=fr['mu'][:,:,D];v['v423']=engine(s,w3,'rank')['mu'][:,:,D];base=s['base']
 cnt=p['cnt'].copy();cnt[p['j'],D[tok]]+=1;emp=np.empty_like(v['full'])
 for jj in (0,1):
  for t in range(8):
   c=cnt.copy();c[jj,D[t]]+=1;emp[jj,:,t,:]=np.divide(c@np.arange(-2,3),c.sum(1),where=c.sum(1)>0,out=np.zeros(2))
 v['practice']=emp;ret={n:model.routes(value,base)[q].tolist() for n,value in v.items()};maxerr=max(float(np.max(abs((P[...,None]*v[n]).sum((1,2))-M[None,:]))) for n in ('full','typed','sign','read8','read5'));assert maxerr<3e-6
 return dict(first=p['s'],J=p['J'],j=p['j'],q=int(q),base=int(base),inc=int(inc),hs=[float(p['h'][D[tok]]),float(p['l'][D[tok]])],cond=s['rules'][q],oldcond=s['oldrule'],route=ret,V={n:a[q].tolist() for n,a in v.items()},m=M.tolist(),p=P[q].tolist(),coherence=maxerr)
def receipt(card,t,target,bank):
 k=token(t,target);ft=features(process(t,target),bank.features,bank.cuts);b=int(apply(ft,card['cond']));bo=int(apply(ft,card['oldcond']));return int(k),b,bo
def read_receipt(c,obs):
 k,b,bo=obs;return {n:int(tab[bo if n in ('frozen','matched') else b][k]) for n,tab in c['route'].items()}
