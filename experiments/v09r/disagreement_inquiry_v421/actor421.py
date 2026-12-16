"""Two competing falsifiable forecasts. NumPy inference uses only public pre-test history."""
import numpy as np
from actor420 import inputs,mix,VAL,FOLD,choose
from actor418 import DU
D=DU.astype(int)+2
def counts_from_observed(root,px,stats,s,o):
 root=np.asarray(root); px=np.asarray(px);n=len(root)
 signed=np.rint(2*root[:,-74:-5].reshape(n,3,23)[:,:,4]).astype(int)
 flags=px[:,:2,-10:-7]
 counts=np.einsum('nat,ntc->nac',flags,np.eye(5)[signed+2]);counts[np.arange(n),s,D[o]]+=1
 return counts
def aligned(c,h):
 # c: batch,question,receipt,action,future category. Ordered quantile coupling common to all receipts.
 prior=(h[:,:,:,None,None]*c).sum(2); common=prior.mean(1);p=prior.cumsum(-1);t=common.cumsum(-1)[:,None]
 lo=p-prior;tl=t-common[:,None];mass=np.maximum(0,np.minimum(p[...,None],t[...,None,:])-np.maximum(lo[...,None],tl[...,None,:]))
 to=np.divide(mass@VAL,prior,out=np.zeros_like(prior),where=prior>0)
 return np.einsum('nqoav,nqav->nqoa',c,to),common@VAL
def prep(ctx,r,px,stats,inc,s,o,reader):
 n=len(r);I=np.arange(n);s,o=np.array(s,int),np.array(o,int);inc=np.array(inc,int);cnt=counts_from_observed(r,px,stats,s,o);hpp=[];cc=[]
 for j in range(2):
  dd=inputs(ctx,inc,s,o,np.full(n,j));hp,hc=mix(dd,reader.ws);hpp.append(hp);cc.append(hc if j==0 else hc[:,:,::-1,:])
 h=np.stack(hpp,1);c=np.stack(cc,1);H,h0=aligned(c,h);mq=h@FOLD;order=np.stack((s,1-s),1);J=I[:,None];cntC=cnt[J,order];mC=mq[J,order];A=ctx[0][:,48:144].reshape(n,2,48)
 feat=np.column_stack((ctx[0][:,:48],A[J,order].reshape(n,-1),np.eye(8)[o],s,inc,cntC.reshape(n,-1),mC.reshape(n,-1),h0[J,order],(cntC*VAL).sum(-1)/(1+cntC.sum(-1))))
 return dict(h=h,H=H,h0=h0,raw=c@VAL,cnt=cnt,s=s,inc=inc,X=feat.astype('float32'))
def pools(b,s):return b[(np.arange(2)[None]!=s[:,None]).astype(int)]
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-80,80)))
def components(d,w):
 X=(d['X']-w['m'])/w['scale'];g=sigmoid((np.tanh(X@w['a']+w['ab'])@w['b']+w['bb']).reshape(-1));prior=pools(w['base'],d['s']);alpha=float(w['alpha']);c=d['cnt']+alpha*prior;n=c.sum(-1);l=c/n[:,:,None];lp=l@VAL
 H=d['H'];h=d['h'];h5=h@FOLD;one=np.eye(2)[None,:,None,:]
 L=(lp[:,None,None,:]*n[:,None,None,:]+one*DU[None,None,:,None])/(n[:,None,None,:]+one)
 l8=h*l[:,:,D]/np.maximum(h5[:,:,D],1e-100);den=g[:,None,None]*l8+(1-g[:,None,None])*h
 wt=g[:,None,None]*l8/den
 mu=wt[:,:,:,None]*L+(1-wt[:,:,:,None])*H
 priorv=g[:,None]*lp+(1-g[:,None])*d['h0']
 nog=g[:,None,None,None]*L+(1-g[:,None,None,None])*H
 return dict(g=g,l8=l8,l=l,L=L,lp=lp,p=den,post=mu,gpost=wt,pre=priorv,nochange=nog,branchmass=g[:,None,None]*l8)
def merge(d,ws):
 zz=[components(d,w) for w in ws];tot=lambda k:sum(z[k] for z in zz)/len(zz);p=tot('p');g=tot('g');mass=tot('branchmass')
 post=sum(z['p'][:,:,:,None]*z['post'] for z in zz)/(len(zz)*p[:,:,:,None]);l8=mass/np.maximum(g[:,None,None],1e-100);l= l8@FOLD
 L=sum(z['branchmass'][:,:,:,None]*z['L'] for z in zz)/(np.maximum(mass,1e-100)[:,:,:,None]*len(zz))
 lpre=sum(z['g'][:,None]*z['lp'] for z in zz)/(len(zz)*g[:,None]);fixed=g[:,None,None,None]*L+(1-g[:,None,None,None])*d['H']
 return dict(p=p,post=post,pre=tot('pre'),g=g,gpost=mass/p,l=l,lpre=lpre,L=L,fixed=fixed)
def values(a,ok):return np.maximum(0,np.where(ok,a,-np.inf).max(-1))
def decide(d,ww,oldq,coin):
 z=merge(d,ww);h=d['h'];m=z['post'];prior=z['pre'];n=len(h);I=np.arange(n);ok0=np.zeros((n,2),bool);ok0[:,0]=d['inc'].astype(bool);ok0[I,d['s']]=True
 ok=ok0[:,None,:]|np.eye(2,dtype=bool)[None];cs=ok[:,:,None,:];nom0=values(prior,ok0);access=values(prior[:,None,:],ok)-nom0[:,None];read=(z['p']*values(m,cs)).sum(-1)-values(prior[:,None,:],ok)
 val=access+read;oo=np.asarray(oldq,int);coin=np.asarray(coin,int)
 pick=np.where(abs(val[:,1]-val[:,0])<=1e-12,oo,(val[:,1]>val[:,0]).astype(int))
 raw_old=choose(d['raw'],cs);mixroute=choose(m,cs);masked=choose(np.broadcast_to(prior[:,None,None,:],m.shape),cs);fixed=choose(z['fixed'],cs)
 c=d['cnt'];one=np.eye(2)[None,:,None,:];sumy=c@VAL;nobs=c.sum(-1);es=sumy[:,None,None,:]+one*DU[None,None,:,None];en=nobs[:,None,None,:]+one;emp=choose(np.divide(es,en,out=np.zeros_like(es),where=en>0),cs)
 # symmetric JS is a pure disagreement question, not our objective.
 a=h@FOLD;b=z['l'];mid=(a+b)/2;js=.5*((a*np.log(np.maximum(a,1e-100)/np.maximum(mid,1e-100))).sum(-1)+(b*np.log(np.maximum(b,1e-100)/np.maximum(mid,1e-100))).sum(-1));jp=np.where(abs(js[:,1]-js[:,0])<=1e-12,oo,(js[:,1]>js[:,0]).astype(int))
 arms={'new':(pick,mixroute),'old':(oo,raw_old),'oldQ_newRead':(oo,mixroute),'newQ_oldRead':(pick,raw_old),'oldQ_emp':(oo,emp),'newQ_emp':(pick,emp),'plain_practice':(coin,emp),'plainQ_newRead':(coin,mixroute),'new_mask':(pick,masked),'new_fixedtrust':(pick,fixed),'repeat':(d['s'],mixroute),'other':(1-d['s'],mixroute),'max_disagree':(jp,mixroute)}
 arms={k:(q,rt[I,q]) for k,(q,rt) in arms.items()}
 return dict(arms=arms,val=val,access=access,read=read,js=js,q=pick,eq=np.max(abs((z['p'][:,:,:,None]*z['post']).sum(2)-prior[:,None,:]),axis=(1,2)),h5=a,hpre=d['h0'],lpre=z['lpre'],H=d['H'],L=z['L'],h=h,raw=d['raw'],**{k:z[k] for k in ('p','post','pre','g','gpost','l')})
