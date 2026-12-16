"""Post-STOP_F arithmetic only; no new tapes, no fitted thresholds or policy selection."""
from audit511 import *
from collections import Counter
assert read('RESULTS.json')['decision']=='STOP_F'
log=raw('F.flow')
out={'results':sha('RESULTS.json'),'arms':{},'deltas':{}}
z=[(g,y[0]) for g,y in zip(raw('F.menu'),raw('F.bits'),strict=True) if y is not None]
def summarize(v):
 x=np.asarray(v);return dict(total=int(x.sum()),ci=ci(x) if len(x)>1 else None)
def slot(a):return 'A' if not a else 'O' if a==1 else 'AB' if a%2 else 'B'
def paid(a):return np.array([[b['loss'] for b in l['blocks']] for l in log[a]])
ordinary=paid('s')
out['s_early']=ordinary[:,:2].sum()
for arm in z[0][0]['bids']:
 rec=[]
 for g,b in z:
  u=g['bids'][arm];j=u['j'];i=u['pick']
  wins=b==3;resc=int((~wins[:,0]&wins[:,j]).sum());harm=int((wins[:,0]&~wins[:,j]).sum())
  rec.append((u['delta']*32,32*u['raw_gain'],resc-harm,resc,harm,i,j,g['v']['bit']))
 def stats(x):
  a,b,c,d,e,i,j,v=np.array(x).T
  return dict(n=len(x),post=a.sum(),raw=b.sum(),real=c.sum(),rescued=d.sum(),hurt=e.sum(),w_t_l=[(c>0).sum(),(c==0).sum(),(c<0).sum()],axis_intact=(v==2).sum())
 kept=[x for x in rec if not x[5]];accepted=[x for x in rec if x[5]]
 ds=dict(kept=stats(kept),used=stats(accepted),kept_quartiles=[stats(a) for a in np.array_split(sorted(kept),4)],
   all_versus_raw_positive=sum(x[2]*(int(bool(x[5]))-int(x[1]>0)) for x in rec),rawpos=sum(x[2] for x in rec if x[1]>0))
 if arm not in ('s','d'):
  adv=ordinary-paid(arm)
  ds['early']=paid(arm)[:,:2].sum();ds['blocks']=adv.sum(0)
  ds['flow']=[summarize(adv[i::2].sum(1)) for i in (0,1)]
 out['arms'][arm]=ds
for a,h in [('11_gen','s'),('11_all','s'),('11_all','11_gen')]:
 rawdiff=[];finish=[];kept=[];splits={};same=0;bykind=Counter()
 for g,x in z:
  u=g['bids'][a];w=g['bids'][h];y=(x==3).sum(0)
  j,k=u['j'],w['j'];i,l=u['pick'],w['pick']
  r=int(y[j]-y[k]);p=int(y[i]-y[l]);rawdiff.append(r);finish.append(p);kept.append(p-r)
  same+=int(j==k)
  tag='same_choice' if i==l else 'both_change' if i and l else 'first_only' if i else 'second_only'
  splits.setdefault(tag,Counter()).update(n=1,real=p,nominated=r,same_j=int(j==k))
  if i!=l:bykind[slot(i)+'_vs_'+slot(l)]+=p
 out['deltas'][a+'-'+h]=dict(same_j=same,bykind=bykind,nom=summarize(rawdiff),final=summarize(finish),veto=summarize(kept),split=splits)
save('diagnosis.json',out)
for k,v in out['arms'].items():
 print(k,v['kept'],v['used'],v['rawpos'],v.get('blocks'))
for k,v in out['deltas'].items():print(k,v['same_j'],v['split'],v['veto'])
print(out['s_early'])
