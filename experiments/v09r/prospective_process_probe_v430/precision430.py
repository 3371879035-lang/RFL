"""Targeted diagnosis of a stored-only reader mismatch. No rollout, no fitting."""
from audit430 import *
def main():
 i=0;o=P30/'blind1';N,M,C,R,W,eq,rf,mi=models();net=Net();beta=read(P30/'cal'/'fit.json')['scale']
 for w in range(WINS):
  for k in 'UT':
   fd=o/'capture'/str(i)/f'window_{w}_{k}';raw,marks,dr,g,cs,n,pb,pre=opening(fd,i,k,w,False,'blind',N,M);one=lambda t:next(a[1] for _,a in marks if a[0]==t);by=lambda t:{a[1]:a[2:] for _,a in marks if a[0]==t};before=one('predict_ninth_before_target');end=one('lock_before_eval');preq=one('ask5');z8s=by('bench8');z9s=by('r9')
   for u,z in before.items():
    r=dr['rows'][u];e=emb1(eq[0],cs[u]);q=preq[u]['q'];z9=z9s[u][0]
    for ds,now in z.items():
     d=int(ds);z8=z8s[u][0][ds];post=end[u]['fork'][ds]['r9']['full'];p0=np.asarray(post);col=end[u]['process430'][ds]
     for typ in ('choice','random'):
      cc=now['mid'][typ];j=cc['j'];m=cc['m'];b=np.array(cc['logL9'][cc['conditioned_z9'].index(z9)]);batch=net.tables(e,r['g'],q,d,z8,np.array(cc['conditioned_z9']))[cc['conditioned_z9'].index(z9),:,j,:];single=net.tables(e,r['g'],q,d,z8,z9)[0,:,j,:];lvec=conditional_logs(batch,m);lone=conditional_logs(single,m);pc=p0*np.exp(beta*lone);pc/=pc.sum();pbat=p0*np.exp(beta*lvec);pbat/=pbat.sum();pp=col[typ]['p']
      if not np.allclose(pc,pp,rtol=1e-11,atol=1e-12):
       a=dict(i=i,w=w,k=k,u=u,d=d,typ=typ,m=m,z8=z8,z9=z9,j=j,number_candidate_z9=len(cc['conditioned_z9']),sealed_logL=b.tolist(),batch_logL=lvec.tolist(),single_logL=lone.tolist(),batch_vs_sealed_logL_max=float(max(abs(lvec-b))),single_vs_batch_network_max=float(np.max(abs(batch-single))),single_vs_recorded_p_max=float(np.max(abs(pc-pp))),batch_vs_recorded_p_max=float(np.max(abs(pbat-pp))));dump(P30/'first_reader_mismatch.json',a);print(a);return
 raise RuntimeError('discrepancy not reproduced')
if __name__=='__main__':main()
