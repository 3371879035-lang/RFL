from field437 import frozen
from actor437 import norm,mem
from world437 import HOME,np,rd,wr,dig,gzip,json,Path,EFFECT,WAIT
def logp(p):return np.log(np.maximum(p,1e-14))
def run():
 o=HOME/'field';au=rd(o/'readback.json');bank,k=frozen();ids=mem('train');A=mem('all_m');Z=mem('all_wait');B=mem('all_branch');rows=[]
 for part in au['parts']:
  fn=o/f"read_{part['i']}.json.gz";assert dig(fn)==part['sha']
  with gzip.open(fn,'rb') as fp:rr=json.load(fp)
  for r in rr:
   iq=r['locks']['wait_only']['q'];active=r['locks']['active']['q']<WAIT
   if iq>=WAIT:continue
   m=r['m'];d=r['d'];seq=np.array(r['timeline'],int);assert seq.shape==(48,3);seq=seq[seq[:,0]==m];n=len(seq)//2
   if n==0:continue
   s=bank.scene(r['x'],k);s.first(d,m);w1=s.w;w2=norm(w1*s.A[:,d,m]);idx=ids[s.nr];on=A[idx,:,d]==m;obs=Z[idx,:,d,iq];Y=EFFECT[B[idx,:,[2,0,3,1][d]]];O=np.eye(3)[Y];hits=(on[:,:,None]*O).sum(1);glob=norm(hits.sum(0)+.5*O.sum((0,1))/O.shape[0]/O.shape[1]+1e-5);base=(hits+glob)/(on.sum(1,keepdims=True)+1);p0=w1@base;b0=w2@base
   pc=[];pf=[];copy=[]
   for z in range(6):
    fit=on&(obs==z);fine=((fit[:,:,None]*O).sum(1)+base)/(fit.sum(1,keepdims=True)+1)
    wz=norm(w1*s.L[iq,:,z]);wzz=norm(w2*s.L[iq,:,z]);pc.append(wz@fine);copy.append(wzz@fine);pf.append(wzz@base)
   z1=seq[:2*n:2,1];y1=seq[:2*n:2,2];y2=seq[1:2*n:2,2];cur=np.array(pc)[z1];car=np.array(copy)[z1];fut=np.array(pf)[z1];dst=np.arange(n)
   effects=[logp(cur[dst,y1])-logp(p0[y1]),logp(car[dst,y2])-logp(b0[y2]),logp(fut[dst,y2])-logp(b0[y2]),logp(fut[dst,y2])-logp(car[dst,y2])]
   rare=[y1!=1]+[y2!=1]*3
   rows.append(dict(id=r['root'],active=active,n=n,signal_changed=int(len(set(z1))>1),agg=[float(a.mean()) for a in effects],rare_n=[int(ra.sum()) for ra in rare],rare_sum=[float(v[ra].sum()) for v,ra in zip(effects,rare)],lag=iq//9))
 def stats(rows):
  if not rows:return None
  gid,inv,c=np.unique([a['id'] for a in rows],return_inverse=True,return_counts=True);weights=1/c[inv];rep=np.random.default_rng(437917).integers(len(c),size=(3200,len(c)))
  def ci(v,den=None):
   a=np.bincount(inv,weights=weights*np.array(v),minlength=len(gid));b=np.ones(len(gid)) if den is None else np.bincount(inv,weights=weights*np.array(den),minlength=len(gid))
   if b.sum()==0:return None
   aa=a[rep].sum(1);bb=b[rep].sum(1);return [float(a.sum()/b.sum()),*map(float,np.quantile(aa[bb>0]/bb[bb>0],[.025,.975]))]
  out=dict(cases=len(rows),roots=len(gid),pairs=sum(r['n'] for r in rows),observed_varying_signal=sum(r['signal_changed'] for r in rows),nonzero_same=sum(r['rare_n'][0] for r in rows),nonzero_next=sum(r['rare_n'][1] for r in rows))
  for j,key in enumerate(('same_tape','copy_to_next','transfer_to_next','transfer_minus_copy')):
   out[key]=ci([r['agg'][j] for r in rows]);out[key+'_rare']=ci([r['rare_sum'][j] for r in rows],[r['rare_n'][j] for r in rows])
  return out
 report=dict(all_preferred_wait=stats(rows),actually_waited=stats([r for r in rows if r['active']]),protocol=dig(HOME/'WITHIN_OR_LATER.md'),source=dig(Path(__file__)),audit=dig(o/'readback.json'));wr(HOME/'within_or_later.json',report)
if __name__=='__main__':run()

