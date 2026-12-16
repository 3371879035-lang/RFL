from exam422 import *
from report422 import rows
def card_prob(bank,ix,wt,rule,q):
 co=bank.O[ix,6:,q];E=bank.bits[ix,6:,q,:];C=E[...,bank.features==2].sum(-1);nc=int((bank.features==2).sum())+1;B=apply(E,rule).astype(int);K=len(ix)
 tab=np.bincount(((C*2+B)*5+co).ravel(),weights=np.broadcast_to((K*wt)[:,None],co.shape).ravel(),minlength=nc*10).reshape(nc,2,5);tC=tab.sum(1);total=tC.sum(0);p=(total+.5)/(total.sum()+2.5);pv=(tC+p)/(tC.sum(-1,keepdims=True)+1);pos=tab[:,1].sum(-1);neg=tab[:,0].sum(-1);rate=(pos+.5)/(pos+neg+1);pB=(tab[:,1]+rate[:,None])/(tC+1);constant=(pos<1e-12)|(neg<1e-12);pB[constant]=rate[constant,None];joint=np.stack((1-pB,pB),1)*pv[:,None,:];cond=joint/joint.sum(2,keepdims=True)
 return p,pv,cond
def worker(args):
 i,o= args;M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);bank=Bank(P22/'bank'/'memory.npz');rr=[];src=o/'stored'/f'{i}.json.gz'
 with gzip.open(src,'rt',encoding='utf8') as g:records=json.load(g)
 groups={}
 for r in records:groups.setdefault((r['w'],r['k']),[]).append(r)
 for (w,k),rs in groups.items():
  fo=o/'capture'/str(i)/f'window_{w}_{k}';d=read(fo/'records.json')
  # Reconstruct retrieval key from public-before history, not held-out labels.
  from audit416 import frames
  RX=frames(fo,k)[0];keys=[];base=[]
  for r in rs:
   u=r['u'];a=d['rows'][u];RR=RX[int(u.split(':')[0])];tr=RR[k,a['first'][0]][0][9];ps=programs(a['opts']);cx,x=encode(tr,a['g'],a['opts'],ps);rt,px,st=pack(a,cx,x,ps);base.append((rt,px[:2],st,r['inc'],a['side19'],a['obs19']))
  pp=parents(M,C,R,ws,bank,*[np.asarray(b) for b in zip(*base)])
  for r,p in zip(rs,pp):
   c=r['card'];v=d['rows'][r['u']];ta=targets(v);tr=ta[p['J']];tok=token(v['incident422'],tr);ix=p['near'];rule,alt,score,wt=bank.propose(ix,p['w'],p['j'],int(D[tok]),process(v['incident422'],tr));assert [list(k) for k in rule]==c['mine'] and [list(k) for k in alt]==c['placebo']
   q=c['q'];g=r['tar'][q];pv,pc,pcx=card_prob(bank,ix,wt,rule,q);_,_,pcp=card_prob(bank,ix,wt,alt,q)
   P=c['p'];table=np.asarray(P)[q];po=table.sum(1,keepdims=True);cmeans=np.divide(table,po,out=np.zeros_like(table),where=po>0)@np.arange(-2,3);pred=float(cmeans[1]-cmeans[0]);vfy=[]
   for ti,t in enumerate(v['verify422']):
    a=process(t,g);b=int(apply(features(a,bank.features,bank.cuts),rule));bp=int(apply(features(a,bank.features,bank.cuts),alt));cc=int((a[2]>bank.cuts[bank.features==2]).sum());yy=r['obs'][ti][q];assert b==r['bits'][ti]['mine'][q] and bp==r['bits'][ti]['placebo'][q] and D[token(t,g)]==yy
    vfy.append(dict(s=yy-2,b=b,changed=int(a[0]>0),cl=int(a[2]),log_C=float(np.log(pc[cc,yy]/pv[yy])),log_B_beyond_C=float(np.log(pcx[cc,b,yy]/pc[cc,yy])),log_placebo_beyond_C=float(np.log(pcp[cc,bp,yy]/pc[cc,yy]))))
   rr.append(dict(i=i,inc=r['inc'],own=c['own'],rare=max(c['h'],c['l'])<=.05,rule=bool(rule),pred=pred,cells=vfy))
 return rr
def calc(rs):
 if not rs:return dict(n=0)
 def score(z):
  if not z:return dict(n=0)
  return dict(n=len(z),**{k:float(np.mean([e[k] for e in z])) for k in ('log_C','log_B_beyond_C','log_placebo_beyond_C')})
 origins=[r['cells'][0] for r in rs];pv=[];obs=[]
 for r in rs:
  b=np.array([z['b'] for z in r['cells']],bool);v=np.array([z['s'] for z in r['cells']])
  if b.any() and not b.all():
   pv.append(r['pred']);obs.append(v[b].mean()-v[~b].mean())
 pv=np.asarray(pv);obs=np.asarray(obs);xn=np.sign(pv*obs)
 return dict(n=len(rs),primary=score(origins),physically_triggered=score([e for e in origins if e['changed']]),visible_path_changed=score([e for e in origins if e['cl']==3]),per_retest=[score([r['cells'][t] for r in rs]) for t in range(4)],same_root_both_conditions=dict(n=len(xn),correct=int((xn>0).sum()),wrong=int((xn<0).sum()),tie=int((xn==0).sum()),mean_observed_signed_with_predicted_sign=float(np.mean(np.sign(pv)*obs)) if len(obs) else None))
if __name__=='__main__':
 o=P22/sys.argv[1];ids=read(o/'start.json')['ids']
 with ProcessPoolExecutor(len(ids)) as ex:rr=sum(list(ex.map(worker,[(i,o) for i in ids])),[])
 out={}; 
 for i,k in enumerate(['open','supported']):
  z=[r for r in rr if r['inc']==i];out[k]={'all':calc(z),'joint_surprise':calc([r for r in z if r['rare']]),'not_joint_surprise':calc([r for r in z if not r['rare']])}
 dump(o/'process_check.json',dict(complete=True,source=sha(o/'audit.json'),protocol=sha(P22/'PROCESS_CHECK.md'),result=out));print(out['open']['all'])
