from data438 import *
from audit435 import receipt
P=H.parent/'feedback_timing_choice_v437'
def context(q,bank,k):
 s=bank.scene(q['x'],k);d,iv=s.initial();vp=bare(s);ww=s.prior
 mu=ww@s.mu;disp=np.sqrt(np.maximum(ww@(s.mu**2)-mu**2,0));pr=s.forecast(ww,s.nn)@EYE
 feat=np.r_[q['x'],np.asarray(iv).ravel(),pr.ravel(),mu,disp,s.nominate(ww,s.nn)[1],ww@s.bank.np[s.nr],np.eye(4)[d],np.eye(3)[vp-1],1/np.sum(ww**2)]
 return s,d,vp,feat
def prog(s,w,n):
 nom=s.nominate(w,n)[0];a=np.full(9,-1,int)
 for y in np.flatnonzero(s.forecast(w,n)[nom-1]>0):
  ww,nn=s.update(w,n,nom,y);a[y]=s.leave(ww,nn,nom)
 return nom,a
def table(q,panels,b,k,al,be):
 mm,zw,wp,br,bc,base=map(np.asarray,zip(*panels));s,d,vp,x=context(q,b,k)
 dp={};pp={}
 for z in np.unique(br[:,vp+1]):pp[z]=prog(s,*s.update(s.prior,s.nn,vp,z))
 for m in np.unique(mm[:,d]):
  s.first(d,m);iq=s.best(s.score(),'ratio');set_reliability(s,al,be)
  zz=zw[mm[:,d]==m,d,iq] if iq<WAIT else br[:,iq-WAIT]
  dp[m]=(iq,{z:prog(s,*s.observe(iq,z)) for z in np.unique(zz)})
 agg=np.zeros(6);jd=np.zeros((5,3));jp=np.zeros((3,3));ct=0
 for f in range(4):
  A,Bb,Cc,Ee=[np.arange(12)+(f+j)%4*12 for j in range(4)]
  y=np.column_stack((np.zeros(12),U[br[Ee,2:]]));net=y.mean(0);hc=np.eye(3)[1+np.sign(y[:,:,None]-y[:,None,:]).astype(int)].mean(0)
  az=br[Bb,vp+1];p_nom=np.array([pp[z][0] for z in az]);p_map=np.array([pp[z][1] for z in az]);p_conf=br[Cc[None,:],p_nom[:,None]+1];ap=p_map[np.arange(12)[:,None],p_conf];cp=bc[Bb,vp+1,None]+bc[Cc[None,:],p_nom[:,None]+1]
  for aa in A:
   m=mm[aa,d];iq,mp=dp[m]
   if iq<WAIT:zs=np.full(12,zw[aa,d,iq]);eprice=wp[aa,d,iq//9]
   else:zs=br[Bb,iq-WAIT];eprice=bc[Bb,iq-WAIT]
   dn=np.array([mp[z][0] for z in zs]);dm=np.array([mp[z][1] for z in zs]);dc=br[Cc[None,:],dn[:,None]+1];ad=dm[np.arange(12)[:,None],dc];cd=base[aa,d]+np.asarray(eprice).reshape(-1,1)+bc[Cc[None,:],dn[:,None]+1]
   assert (ad>=0).all() and (ap>=0).all()
   adisc=np.maximum(0,1-cd/128)*net[ad];pdisc=np.maximum(0,1-cp/128)*net[ap]
   agg+=np.array([adisc.mean(),pdisc.mean(),net[ad].mean(),net[ap].mean(),cd.mean(),cp.mean()]);hh=hc[ad,ap];jd[m%5]+=hh.mean((0,1))
   for sg in np.unique(EFFECT[az]):jp[sg]+=hh[EFFECT[az]==sg].sum((0,1))/144
   ct+=1
 agg/=ct;jd/=ct;jp/=ct
 assert np.allclose(jd.sum(0),jp.sum(0)) and abs(jd.sum()-1)<1e-8
 return dict(x=x.tolist(),v=agg.tolist(),jd=jd.tolist(),jp=jp.tolist())
def worker(arg):
 i,which=arg;bank,k=frozen();a=rd(S/'strength.json');od={'old':P/'field','calread':S/'field','fresh':H/'practice'}[which];src=od/f'run_{i}.jsonl.gz';assert rd(od/f'exit_{i}.json')['sha']==dig(src)
 dst=H/'labels_fixed'/f'{which}_{i}.jsonl.gz';n=0
 with gzip.open(src,'rb') as f,gzip.open(dst,'xt',encoding='utf8',compresslevel=1) as out:
  for name,v in map(json.loads,f):
   if name in ('root','case'):
    q=v['q'] if name=='root' else v[0];pans=[]
   if name=='held':
    raw,ed,c=v;assert raw['t']==40+len(pans);es,cs,_=receipt(raw,q['r'],q['g']);assert ed==[es[j] for j in range(4)] and c==[cs[j] for j in (1,2,3)];pans.append(compact(q,raw,ed,c))
   if name=='end':
    assert len(pans)==48 and q['root']==v
    row=table(q,pans,bank,k,a['alpha'],a['beta']);row.update(root=v,source=[i,q['k'],q['w'],q['h']],corpus=which);out.write(enc(row)+'\n');n+=1
 meta=dict(n=n,source=dig(src),sha=dig(dst),i=i,corpus=which);wr(H/'labels_fixed'/f'{which}_{i}.json',meta);return meta
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('corpora',nargs='+',choices=['old','calread','fresh']);ap.add_argument('--jobs',type=int,default=8);args=ap.parse_args();(H/'labels_fixed').mkdir(exist_ok=True)
 with ProcessPoolExecutor(args.jobs) as pool:r=list(pool.map(worker,[(i,w) for w in args.corpora for i in range(8)]))
 print([(a['corpus'],a['i'],a['n']) for a in r],flush=True)

