from card424 import *
from read419 import opening
from actor423 import cond_rule
def perm(B,O,q,ids,rng):
 A=B.copy();pos=np.repeat(ids,6);Z=O[:,:6,q].reshape(-1);b=A[:,:6,q].copy().reshape(len(Z),-1);moved=0
 for v in np.unique(Z):
  ix=np.flatnonzero(Z==v);j=ix[rng.permutation(len(ix))];b[ix]=b[j].copy();moved+=int((pos[ix]!=pos[j]).sum())
 A[:,:6,q]=b.reshape(len(A),6,-1);return A,moved/len(Z)
def pairY(Y,q,base):
 y=Y.mean(1);x=[y[:,q]]
 if base==1-q:x.extend((y[:,base],y[:,q]-y[:,base]))
 return np.stack(x,1)
def risk(Ds,Ts,rule,q,base):
 bits,O,Y,w=Ds;Y=pairY(Y,q,base);Yt=pairY(Ts[2],q,base);bits2,O2,_,w2=Ts
 # First six discovery traces and distinct last six testing traces; never share a numeric root.
 b=apply(bits[:,:6,q],rule).astype(float);v=O[:,:6,q];bb=apply(bits2[:,6:,q],rule).astype(float);vv=O2[:,6:,q];reg=(w@w)/6;gain=0.
 for k in range(5):
  W=(v==k)*w[:,None]/6;n=W.sum();mu=(W.sum(1)@Y+reg*(w@Y))/(n+reg);p0=(W*b).sum()/max(n,1e-20);x=b-p0;coef=((W*x).sum(1)@(Y-mu))/((W*x*x).sum()+reg);d=(bb-p0)[:,:,None]*coef;pre=Yt[:,None,:]-mu;gain+=np.sum((vv==k)*w2[:,None]/6*np.mean(2*pre*d-d*d,axis=-1))
 return float(gain)
def worker(i):
 o=P24/'exam1';N=base_net();M=oldactor(False);C=learned(False);R=loader(False);W=weights421(False);bank,YY=archive();ids=[]
 for a in read(P22/'trace_archive'/'done.json')['workers']:
  with np.load(V21/'practice1'/f"data_{a['i']}.npz") as f:ids.extend(f['id'].tolist())
 ids=np.asarray(ids);rr=[]
 for w in (0,6):
  for k in 'UT':
   fd=o/'capture'/str(i)/f'window_{w}_{k}';_,ms,d,gr,cs,_,_,_=opening(fd,i,k,w,False,'blind',N,M);pp=public_batch(cs,gr,M,C,R,W,bank);cards=next(a[1] for _,a in ms if a[0]=='pred424')
   for u,p in pp.items():
    if cs[u]['inc']!=0:continue
    c=cards[u];q,base=c['q'],c['base'];near=p['near'];O=bank.O[near];bits=bank.bits[near];n=len(near);w0=p['w'];t4=d['rows'][u]['incident424'];g=cs[u]['tar'][p['J']];v=D[token(t4,g)];ref=O[:,:6,p['j']]==v;ps=(n*6*(w0@ref.mean(1))+.5)/(n*6+2.5);ww=w0*(ref.sum(1)+ps)/7;ww/=ww.sum();Y=YY[near];K=ids[near];rng=np.random.default_rng([424619,i,w,int(k=='T'),*map(int,u.split(':'))]);A,pr=perm(bits,O,q,K,rng);actual=cond_rule(bits,O,Y,ww,q,base,bank.features)[0];assert actual==c['cond'];null=cond_rule(A,O,Y,ww,q,base,bank.features)[0];unique=rng.permutation(np.unique(K));half=np.isin(K,unique[:len(unique)//2]);gains=[]
    for s in (half,~half):
     tr,te=np.flatnonzero(s),np.flatnonzero(~s);assert not set(K[tr])&set(K[te]);wt=ww[tr]/ww[tr].sum();wt2=ww[te]/ww[te].sum();dt=(bits[tr],O[tr],Y[tr],wt);tt=(bits[te],O[te],Y[te],wt2);ab,_=perm(dt[0],dt[1],q,K[tr],rng);nt=(ab,*dt[1:]);gains.append([risk(ds,tt,cond_rule(*ds,q,base,bank.features)[0],q,base) for ds in (dt,nt)])
    rr.append([len(actual),len(null),pr,*np.mean(gains,0).tolist()])
 return dict(i=i,rows=rr)
if __name__=='__main__':
 out=P24/'null1';out.mkdir()
 with ProcessPoolExecutor(8) as ex:parts=list(ex.map(worker,range(8)))
 a=np.asarray([row for z in parts for row in z['rows']]);g=a[:,3]-a[:,4];outz=dict(complete=True,n=len(a),actual_nonempty=int((a[:,0]>0).sum()),null_nonempty=int((a[:,1]>0).sum()),actual_two=int((a[:,0]==2).sum()),null_two=int((a[:,1]==2).sum()),fraction_moved_to_other_numeric_root=float(a[:,2].mean()),held_actual_over_sign_mse_gain=float(a[:,3].mean()),held_null_over_sign_mse_gain=float(a[:,4].mean()),actual_minus_null=float(g.mean()),by_source=[dict(i=z['i'],n=len(z['rows']),actual_minus_null=float(np.mean([r[3]-r[4] for r in z['rows']]))) for z in parts],source=sha(P24/'NULL_CHECK.md'),code=sha(P24/'null424.py'),records=parts);dump(out/'result.json',outz);print({k:v for k,v in outz.items() if k!='records'})
