"""Correct the two Boolean counter fields in the first extraction's metadata; factual arrays stand unchanged."""
from common392 import *
import itertools
z=defaultdict(Counter);ids=[];by={}
for i in range(8):
 v=arr(E/'facts'/f'{i}.npz')
 for k in K:
  exe=v[k+'_exe'];B=v[k+'_B'];bits=v[k+'_bits'];ok=v[k+'_reach'];g=v[k+'_g'];u=v[k+'_u'];I=np.arange(len(g));y=yscore(B[:,None,None],bits,g[:,None,None]);sub=Counter()
  for a,b in itertools.combinations(range(4),2):
   same=exe[:,:,a]==exe[:,:,b];sd=same&(bits[:,:,a]!=bits[:,:,b])&ok
   d=y[:,:,a]-y[:,:,b];N=d[I,u];F=d[I,1-u];modified=(N!=F)&ok.all(1);strict=(N*F<0)&ok.all(1);sx=(exe[:,0,a]==exe[:,1,a])&(exe[:,0,b]==exe[:,1,b]);collapse=same[:,0]!=same[:,1]
   def C(**v):sub.update({k0:int(np.asarray(t).sum()) for k0,t in v.items()})
   C(within_pairs=ok,same_exe=ok&same,same_exe_diff_end=sd,same_exe_diff_utility=ok&same&(d!=0),paired_effects=ok.all(1),modified=modified,strict=strict,modified_same_exe=modified&sx,strict_same_exe=strict&sx,modified_one_coalesced=modified&collapse)
   if i==3 and k=='T' and len(ids)<3:
    ri,arm=np.where(sd); 
    if len(ri):
     l=int(ri[0]);p=int(arm[0]);ids.append(dict(source=i,k=k,root=int(v[k+'_ids'][l]),slot=p,commands=[a,b],executed=int(exe[l,p,a]),base=int(B[l]),ends=bits[l,p,[a,b]].tolist()))
  z[k].update(sub);by[str(i)+'/'+k]=sub
put(E/'facts/receipt_readback.json',dict(physical=z,source=by,examples=ids,metadata='original Boolean aggregates same_exe and same_exe_diff_end from facts1 are invalid; use these native-array counts'))
print(dict(z))
