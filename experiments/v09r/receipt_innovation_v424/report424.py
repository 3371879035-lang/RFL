from source424 import *
from actor424 import DU8
def allrows(o):
 rr=[]
 for a in read(o/'audit.json')['workers']:
  f=o/'stored'/f"{a['i']}.json.gz";assert sha(f)==a['sha']
  with gzip.open(f,'rt',encoding='utf-8') as g:rr.extend(json.load(g))
 return rr
def analyze(R,CI=True):
 if not R:return dict(n=0)
 n=len(R);I=np.arange(n);q=np.asarray([r['q'] for r in R]);base=np.asarray([r['base'] for r in R]);S=np.asarray([r['i'] for r in R]);W=np.asarray([r['w'] for r in R]);Z=np.asarray([r['fold_half'] for r in R])/16;U=np.concatenate((np.zeros((n,2,1)),Z),2);Y=U.mean(1);V=lambda a:Y[I,a+1];F=lambda a:U[I,:,a+1];step=np.asarray([r['step'] for r in R]);k=np.asarray([r['obs'][0] for r in R]);bit=np.asarray([r['obs'][1] for r in R]);tile=np.asarray([r['k'] for r in R]);arity=np.asarray([len(r['cond']) for r in R]);A={nm:np.array([r['actions'][nm] for r in R]) for nm in R[0]['actions']};A['stop']=base;P={nm:np.column_stack((np.zeros(n),[r['pred'][nm] for r in R])) for nm in R[0]['pred']};prior=np.column_stack((np.zeros(n),[r['m'] for r in R]));legal=np.eye(2,dtype=bool)[q];t=I[base>=0];legal[t,base[t]]=True;best=np.maximum(0,np.where(legal,Y[:,1:],-np.inf).max(1));rng=np.random.default_rng(424285);sources=np.unique(S)
 def summary(x,a,b,ii):
  if not len(ii):return {'n':0}
  dd=x[ii];u=F(a)[ii]-F(b)[ii];nr=len(ii)
  return dict(n=nr,mean=float(dd.mean()),better=int((dd>0).sum()),worse=int((dd<0).sum()),equal=int((dd==0).sum()),changed=int((a[ii]!=b[ii]).sum()),bothhalves_better=int((u.min(1)>0).sum()),bothhalves_worse=int((u.max(1)<0).sum()),halves=u.mean(0).tolist(),new_best_old_not=int(((V(b)[ii]<best[ii])&(V(a)[ii]==best[ii])).sum()),old_best_new_not=int(((V(a)[ii]<best[ii])&(V(b)[ii]==best[ii])).sum()),by_source={str(s):float(dd[S[ii]==s].mean()) for s in np.unique(S[ii])},by_track={t:float(dd[tile[ii]==t].mean()) for t in np.unique(tile[ii])})
 def compare(nn,rr,ii=None,interval=False):
  ii=I if ii is None else ii;a,b=A[nn],A[rr];x=V(a)-V(b);out=summary(x,a,b,ii)
  if interval and CI and len(ii):
   ws=12;z=np.zeros((len(sources),ws,2));ind=np.searchsorted(sources,S[ii]);np.add.at(z[:,:,0],(ind,W[ii]),x[ii]);np.add.at(z[:,:,1],(ind,W[ii]),1);sel=rng.integers(ws,size=(4000,len(sources),ws));val=z[np.arange(len(sources))[None,:,None],sel].sum((1,2));nz=val[:,1]>0;out['window_resample_95']=np.quantile(val[nz,0]/val[nz,1],[.025,.975]).tolist()
  return out
 def risk(nm):
  a=A[nm];b=A['unread'];fx=P[nm];err=fx[:,1:]-Y[:,1:];marg=(np.where(legal,err**2,0).sum(-1)+legal.all(-1)*(err[:,0]-err[:,1])**2)/(legal.sum(-1)+legal.all(-1));new=A[nm];old=A['matched'];v0=(old<0)&(new>=0);chg=(a!=b)
  def bias(ms,against):
   aa=I[ms];bb=against[aa];target=Y[aa,a[aa]+1]-Y[aa,bb+1];diff=fx[aa,a[aa]+1]-fx[aa,bb+1];return dict(n=len(aa),forecast=float(diff.mean()),observed=float(target.mean()),up=int((target>0).sum()),down=int((target<0).sum()),equal=int((target==0).sum())) if len(aa) else dict(n=0)
  return dict(legal_mse=float(marg.mean()),excess_edits_vs_matched=bias(v0,old),when_leave_prior=bias(chg,b),mean_delta_of_tested_value=float((fx[I,q+1]-prior[I,q+1]).mean()))
 pairs={nm:compare('full',nm,interval=(nm in ('matched','v423','unread','read8','read5','practice','typed','sign'))) for nm in A if nm!='full'}
 stages={a+'--'+b:compare(a,b,interval=True) for a,b in [('read8','read5'),('read5','unread'),('matched','unread'),('typed','matched'),('sign','matched'),('practice','matched'),('v423','matched')]}
 sig={str(s):dict(n=int((k==s).sum()),whole=compare('full','unread',I[k==s]),condition=compare('full','read8',I[k==s]),finer=compare('read8','read5',I[k==s])) for s in range(8) if np.any(k==s)}
 a=A['full'];b=A['matched'];u=A['unread'];nvs=V(a)-V(b);conf={};ixp=sorted(set((int(s),int(w)) for s,w in zip(S,W)));ids=[r['id'] for r in R];cluster={}
 for v,i0 in zip(ids,zip(S,W)):cluster.setdefault(v,set()).add(i0)
 for nm,ms in [('new_alone_departs',(a!=b)&(b==u)),('old_alone_departs',(a!=b)&(a==u)),('both_depart_differently',(a!=b)&(a!=u)&(b!=u))]:
  ix=I[ms];conf[nm]=dict(detail=compare('full','matched',ix),contribution=float(nvs[ix].sum()/n))
 methods={nm:dict(adopt=int((a>=0).sum()),vs_t4=float((V(a)-V(base)).mean()),cost=0 if nm=='stop' else int(step.sum()),**({'calibration':risk(nm)} if nm in P else {})) for nm,a in A.items()}
 ex={}
 for nm,(first,second,mask,sign) in {'learns_correct':('full','unread',I>=0,1),'learns_error':('full','unread',I>=0,-1),'condition_help':('full','read8',I>=0,1),'condition_harm':('full','read8',I>=0,-1),'zero_type_help':('read8','read5',DU8[k]==0,1),'zero_type_harm':('read8','read5',DU8[k]==0,-1)}.items():
  diff=V(A[first])-V(A[second]);ms=mask&(diff*sign>0)
  if np.any(ms):
   j=int(np.argmax(np.where(ms,diff*sign,-np.inf)));r=R[j];ex[nm]={key:r[key] for key in ('i','w','k','id','u','q','base','obs','cond','m','actions','pred','fold_half','step')};ex[nm]['difference']=float(diff[j])
 return dict(n=n,unique_ids=len(cluster),ids_crossing_blocks=sum(len(v)>1 for v in cluster.values()),funded_blocks=len(ixp),steps=int(step.sum()),reachable_unequal=int(((np.where(legal,abs(Y[:,1:]),0).max(1))>0).sum()),nonempty_rules=int((arity>0).sum()),conjunctions=int((arity==2).sum()),matched_conditions=int(bit.sum()),terminal_zero_cases=int((DU8[k]==0).sum()),mean_expected_value_of_last_trial=float(np.mean([r['exp_voi'] for r in R])),max_center_error=float(max(r['coherence'] for r in R)),realized_receipt_logloss=float(np.mean([-np.log(r['pr']) for r in R])),methods=methods,new_minus=pairs,stages=stages,by_observation=sig,departures=conf,examples=ex)
if __name__=='__main__':
 o=P24/sys.argv[1];rr=allrows(o);res={k:analyze([r for r in rr if r['inc']==i],sys.argv[1]!='wire') for i,k in enumerate(('open','supported'))};ct=Counter();ph=Counter()
 for r in read(o/'audit.json')['workers']:ct.update(r['counts']);ph.update(r['physical'])
 dump(o/'result.json',dict(complete=True,read=sha(o/'audit.json'),report=sha(P24/'report424.py'),counts=ct,physical=ph,result=res));print({k:{'n':v['n'],'full-matched':v['new_minus']['matched']['mean'] if v['n'] else None} for k,v in res.items()})
