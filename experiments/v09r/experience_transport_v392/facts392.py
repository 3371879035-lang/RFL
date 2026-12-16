"""Uncollapse factual execution and actual terminal goal bits from old DISCOVERY routes only. Not a simulator."""
from common392 import *
from concurrent.futures import ProcessPoolExecutor
def code(q):return sum(int(x)*4**j for j,x in enumerate(q))
def src(i):
 base=OLD/'run1'/str(i);end=js(OLD/'run1/train_end.json')['waves'];cfg=js(OLD/'run1/start.json')['cfg'];M={k:models(i,k) for k in K};D={k:defaultdict(list) for k in K};co=defaultdict(Counter)
 for j in range(end):
  if j%cfg['cycle']>=cfg['cycle']-cfg['validation_waves']:continue
  d=base/f'{j:03}_practice'
  with gzip.open(d/'native_routes.jsonl.gz','rt',encoding='utf8') as f:routes={tuple(ky):(bits,tr,rc) for ky,bits,tr,rc in map(json.loads,f)}
  with np.load(d/'before_first.npz') as F,np.load(d/'before_terminal.npz') as O,np.load(d/'terminal_bits.npz') as T:
   for k in K:
    t=k+'_';sel=O[t+'sel'];pre=F[t+'pre'][sel];ids=F[t+'ids'][sel];ab=F[t+'ab'][sel];g=F[t+'g'][sel];ky=F[t+'ky'][sel];reach=O[t+'arr'][sel];nm=O[t+'nom'][sel];obs=O[t+'obs'][sel];bits=T[t+'bits'];B=bits[:,0,0];role,u=orient(ids,pre,*M[k],i);pair=[extract(pre,obs,reach,nm,role,np.full(len(sel),p,int),*M[k]) for p in (0,1)];X=np.stack([a for a,_ in pair],1);inc=np.stack([a for _,a in pair],1);R=np.full((len(sel),2,4),-1,np.int16);m3=np.full((len(sel),2),-1,np.int16)
    for l in range(len(sel)):
     for p in (0,1):
      if not reach[l,p]:continue
      nc=tuple(ky[l])+(ab[l,p],);run=[]
      for ar in range(4):
       bit,tr,rc=routes[nc+(-1 if ar==nm[l,p] else ar,)];assert bit==bits[l,p,ar+1] and rc[4][1]==ar;R[l,p,ar]=rc[4][2];m3[l,p]=rc[3][2];run.append(tr)
      for a in range(4):
       for b in range(a+1,4):
        same=R[l,p,a]==R[l,p,b];c=co[k];c.update(within_pairs=1,same_exe=same,same_exe_diff_end=same and bits[l,p,a+1]!=bits[l,p,b+1],same_exe_diff_trace=same and run[a][4:]!=run[b][4:])
     if not reach[l].all():continue
     Y=yscore(B[l],bits[l,:,1:],g[l]);n=int(u[l]);p=1-n;c=co[k]
     for a in range(4):
      for b in range(a+1,4):
       dn=Y[n,a]-Y[n,b];df=Y[p,a]-Y[p,b];same=np.array_equal(R[l,n,[a,b]],R[l,p,[a,b]]);collapsed=[R[l,h,a]==R[l,h,b] for h in (n,p)];c.update(paired_effects=1,modified=dn!=df,modified_same_exe=int(dn!=df and same),modified_one_coalesced=(dn!=df and collapsed[0]!=collapsed[1]),strict=dn*df<0,strict_same_exe=dn*df<0 and same)
    for name,v in dict(ids=ids,g=g,u=u,role=role,x=X,inc=inc,reach=reach,nom=nm,B=B,bits=bits[:,:,1:],exe=R,e3=m3).items():D[k][name].append(v)
 out=E/'facts';npz(out/f'{i}.npz',**{k+'_'+nm:np.concatenate(val) for k,m in D.items() for nm,val in m.items()});return i,{k:{j:int(x) for j,x in v.items()} for k,v in co.items()}
def main():
 d=E/'facts';d.mkdir();co=defaultdict(Counter);subs={}
 with ProcessPoolExecutor(max_workers=5) as ex:
  for i,res in ex.map(src,range(8)):
   subs[i]=res
   for k,v in res.items():co[k].update(v)
 put(d/'summary.json',dict(roots=js(E/'archive/index.json')['roots'],source=subs,physical=co))
if __name__=='__main__':main()
