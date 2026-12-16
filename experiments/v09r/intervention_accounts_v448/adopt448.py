from world448 import *
def main():
 f=[]
 for sh in rd(ROOT/'active_b'/'done.json')['shards']:
  path=ROOT/'active_b'/('batch_%d.npz'%sh['i']);assert dig(path)==sh['data']
  with np.load(path) as z:f.append({k:z[k] for k in ('rt','F','Y','reserve','check','rev_pred','rev_nom','rev_fin','rev_whole','fee','rev_on')})
 d={k:np.concatenate([u[k] for u in f]) for k in f[0]};Y=d['Y'].mean(1);a=np.arange(len(Y));_,iv,n=np.unique(d['rt'],return_inverse=True,return_counts=True);w=1/n[iv];mean=lambda z:float(np.average(z,weights=w));post=[];Bs=[]
 for i in (0,1):
  fin=d['rev_fin'][:,i];end=np.minimum(256,d['fee']+d['rev_whole'][:,i]);post.append((end*Y[a,d['F']]+(256-end)*Y[a,fin])/256);p=d['rev_pred'][:,i];hist=np.stack([(d['check']//3==c).mean(1) for c in range(6)],-1);cols=np.array([relevant(int(q)) for q in d['reserve']]);Bs.append(np.take_along_axis(1+(p*p-2*p*hist).sum(-1),cols,1).mean(1))
 diff=int(np.sum(d['rev_nom'][:,0]!=d['rev_nom'][:,1]));bs=mean(Bs[0]-Bs[1]);ar=mean(post[1]-post[0]);z=dict(utc=time.time(),sources={s:dig(ROOT/s) for s in ('amendment/lock.json','active_b/done.json','REVISION.md','adopt448.py')},rows=len(Y),roots=len(set(d['rt'])),fired=int(d['rev_on'].sum()),distinct_practiced_nominees=diff,distinct_retained=int(np.sum(d['rev_fin'][:,0]!=d['rev_fin'][:,1])),brier_reduction=bs,area256_difference=ar,adopted=bool(diff>0 and bs>0 and ar>=0),rule='different proposals actually tried, improves independent intervention Brier and nonnegative costed area');wr(ROOT/'adoption.json',z);print(enc(z))
if __name__=='__main__':main()

