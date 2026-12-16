from native446b import ARMS
from gates446b import *
class RootMeans:
 def __init__(self,rt):
  self.u,self.iv,self.n=np.unique(rt,return_inverse=True,return_counts=True);self.idx=np.random.default_rng(44680195).integers(len(self.u),size=(3000,len(self.u)))
 def stat(self,x):
  z=np.asarray(x);a=np.bincount(self.iv,weights=z.mean(1)/self.n[self.iv],minlength=len(self.u));return [float(a.mean()),*np.quantile(a[self.idx].mean(1),(.025,.975)).tolist()]
def roots(p):
 ss=[]
 for d in sorted(p.glob('data_*.npz')):
  with np.load(d) as z:ss.extend(z['rt'].tolist())
 return set(ss)
def main():
 keys=('rt','inc','rules','ch','first','firstO','prior','cp','y','route','levels','reads','choice','q','vt','hyp','origin','E','offset','same','valid')
 d=load('blind',keys);rt=d['rt'];S=RootMeans(rt);n=len(rt);a=np.arange(n)[:,None];b=np.arange(2)[None,:];I=d['inc'][:,None];F=d['route'];Y=d['y'].mean(2);halves=[d['y'][:,:,j::2].mean(2) for j in (0,1)];val=lambda a0,y=Y:y[a,b,a0];f=d['first'];va=d['valid'];seen=d['E'][...,0,0]>0;cl=np.where(~seen,0,1+(f[...,0]!=I).astype(int));prior_reversed=seen&(f[...,3]!=f[...,0]);E=d['E'];lev=d['levels'];choice=d['choice']
 def info(j):
  A=F[...,j,:];one=d['firstO'] if j==5 else f;yr=val(A[...,0]);y0=val(I);y1=val(one[...,0]);c=A[...,1];c1=one[...,1];s2=yr-y1;s1=y1-y0;ac2=y1+(1-c/B)*s2;ac1=y0+(1-c1/B)*s1;h=yr-c/B*np.maximum(0,s2)
  return dict(future=yr,area=ac2,pricedH=h,steps=c,twosteps=c+c1,twoarea=(ac2+ac1)/2,absolute_with_source=c+c1+d['ch'][:,None])
 arrs=[info(k) for k in range(len(ARMS))]
 def comp(j,k):
  p=F[...,j,:];q=F[...,k,:];z=val(p[...,0])-val(q[...,0]);g=[val(p[...,0],h)-val(q[...,0],h) for h in halves];m={l:S.stat((v-arrs[k][l])*(1 if l in ('steps','twosteps','absolute_with_source') else 1000)) for l,v in arrs[j].items()};return dict(metrics=m,changed=int((p[...,0]!=q[...,0]).sum()),nominated_different=int((p[...,2]!=q[...,2]).sum()),better_flat_worse=[int(v.sum()) for v in (z>0,z==0,z<0)],both_halves_better_worse=[int(np.sum((g[0]>0)&(g[1]>0))),int(np.sum((g[0]<0)&(g[1]<0)))])
 pairs=[(0,k) for k in (1,2,3,4,5,6,7)]+[(1,4),(1,5),(2,4),(3,4),(9,8),(9,12),(9,4),(8,4),(10,8),(11,8)]
 metrics={ARMS[j]+'-'+ARMS[k]:comp(j,k) for j,k in pairs}
 route={nm:dict(visit2_mean_steps=S.stat(arrs[j]['steps']),two_mean_steps=S.stat(arrs[j]['twosteps']),future=S.stat(arrs[j]['future']),bought_levels=np.bincount(lev[...,j].ravel(),minlength=3),choices={int(h):int(np.sum(choice[...,j]==h)) for h in np.unique(choice[...,j])}) for j,nm in enumerate(ARMS)}
 questions={}
 for k in range(4):
  qs=d['q'];p=qs[...,k,:];z=qs[...,0,:];phys=np.zeros(va.shape,bool)
  from questions446 import descriptor
  for i in range(n):
   for t in (0,1):phys[i,t]=descriptor(p[i,t,0],d['rules'][i])!=descriptor(z[i,t,0],d['rules'][i])
  opo=np.any(np.sort(p[...,1:],axis=-1)!=np.sort(z[...,1:],axis=-1),axis=-1);nt=np.any(d['vt'][...,k,:]!=d['vt'][...,0,:],axis=-1)
  questions[KEYS[k]]=dict(own_recipe=int((d['origin'][...,k]==k).sum()),changed=int((~d['same'][...,k]).sum()),physical=int(phys.sum()),pair=int(opo.sum()),different_six_possible_nominations=int(nt.sum()),previous_status=[dict(n=int((cl==s).sum()),eligible=int(((cl==s)&va).sum()),physical=int(((cl==s)&phys).sum())) for s in (0,1,2)])
 O=F[...,4,:];good=np.ones((*va.shape,4),bool)
 for h in halves:good&=h>val(O[...,0],h)[...,None]
 def wins(ix):return np.take_along_axis(good,ix[...,None],axis=-1)[...,0]
 available=good.any(-1);op={}
 for k,nm in enumerate(KEYS):
  paid=F[...,8+k,:];warm=available&va;got=d['vt'][...,k,:]
  op[nm]=dict(any_on_both_banks=int(available.sum()),has_opposition=int(warm.sum()),signed_any=int((warm&np.take_along_axis(good,got,axis=-1).any(-1)).sum()),actual_paid_nominated=int((warm&wins(paid[...,2])).sum()),actual_paid_retained=int((warm&wins(paid[...,0])).sum()))
 for j in (0,1,2,3,6):
  r0=F[...,j,:];op['adaptive_'+ARMS[j]]=dict(opened_when_better_exists=int((available&(lev[...,j]>0)).sum()),deployed_better=int(wins(r0[...,0]).sum()))
 pr=rd(BASE/'practice_valid'/'done.json');bl=rd(BASE/'blind'/'done.json');ro=roots(BASE/'practice_valid');rb=set(rt);past=set()
 for g in (V445/'practice_b',V445/'blind',PRE/'practice',PRE/'blind',OLD/'practice',OLD/'blind',P/'practice',P/'blind'):past.update(roots(g))
 assert not (ro&rb or past&(ro|rb))
 sumct=lambda m:sum((Counter(s['ct']) for s in m['shards']),Counter());dos=rd(BASE/'buyer'/'lock.json')
 Etrue=d['E'];selected=choice[...,0];readpaid=(lev[...,0]>0)&(selected==2);qpa=F[...,9,:];qmask=F[...,12,:];ff=val(qpa[...,0])-val(qmask[...,0]);changed=readpaid&(qpa[...,0]!=qmask[...,0]);diagn=dict(took_error_route=int((selected==2).sum()),compares_same_reading_different_final=int(changed.sum()),better_flat_worse=[int(np.sum(changed&v)) for v in (ff>0,ff==0,ff<0)],previous_approved=int((cl==2).sum()),previous_veto=int((cl==1).sum()),unexpected_veto=int(((cl==1)&prior_reversed).sum()),unexpected_approved=int(((cl==2)&prior_reversed).sum()))
 witness={}
 for nm,sl in [('own_paid_change',changed),('error_vs_shared_better',readpaid&(val(F[...,0,0])>val(F[...,1,0]))),('error_vs_shared_worse',readpaid&(val(F[...,0,0])<val(F[...,1,0]))),('example_paid_contradiction',va&prior_reversed&(~d['same'][...,1]))]:
  ix=np.argwhere(sl)
  if len(ix):
   i,h=ix[0];witness[nm]=dict(i=int(i),b=int(h),root=rt[i],first=f[i,h],rules=d['rules'][i],E=d['E'][i,h],q=d['q'][i,h,:2],forecast=d['hyp'][i,h,:2],signed=d['vt'][i,h,:2],what_bought=choice[i,h,:4],reading=d['reads'][i,h,[0,1,8,9,12]],paid=[F[i,h,j] for j in (0,1,4,8,9,12)],Y=Y[i,h],halves=[y[i,h] for y in halves])
 out=dict(n=n,roots=len(S.u),practice_n=pr['n'],practice_roots=len(ro),prior_roots_checked=len(past),overlaps=0,visits=va.size,eligible=int(va.sum()),source_states=np.bincount(cl.ravel(),minlength=3),actual_memory=diagn,mute_specific=d['offset'].sum((0,1)),mute_when_contradicted=(d['offset']*prior_reversed[...,None]).sum((0,1)),practice_minutes=(pr['utc']-rd(BASE/'practice_valid'/'start.json')['utc'])/60,blind_minutes=(bl['utc']-rd(BASE/'blind'/'start.json')['utc'])/60,practice_counts=sumct(pr),blind_counts=sumct(bl),generator=rd(BASE/'generator'/'lock.json'),buyer=dict(roots=dos['total_roots'],quarter=dos['quarter_roots'],counts=dos['counts'],lam={key:[z['lam'] for z in arr] for key,arr in dos['models'].items()}),routes=route,questions=questions,comparisons=metrics,opportunities=op,witness=witness)
 wr(BASE/'result.json',out);print(enc({k:out[k] for k in ('n','roots','practice_roots','visits','eligible','actual_memory','mute_specific','practice_minutes','blind_minutes')}))
if __name__=='__main__':main()

