from field447 import ARMS
from world447 import *
from policy447 import YV
class Cluster:
 def __init__(self,r):
  self.u,self.ix=np.unique(np.repeat(r,2),return_inverse=True);self.boot=np.random.default_rng(4478401).integers(len(self.u),size=(2500,len(self.u)))
 def stat(self,m,mask=None):
  v=np.asarray(m,dtype=float).ravel();ok=np.ones(len(v),bool) if mask is None else np.asarray(mask).ravel();n=np.bincount(self.ix[ok],minlength=len(self.u));S=np.bincount(self.ix[ok],weights=v[ok],minlength=len(self.u));keep=n>0
  if not np.any(keep):return None
  means=S/np.maximum(n,1);a=means[self.boot].sum(1)/np.maximum(1,keep[self.boot].sum(1));return [float(means[keep].mean()),*np.quantile(a,[.025,.975]).tolist()]
def read(ph,keys):
 o=ROOT/ph;ls=[]
 for v in rd(o/'done.json')['shards']:
  file=o/f"data_{v['i']}.npz";assert dig(file)==v['npz']
  with np.load(file) as f:ls.append({k:f[k] for k in keys})
 return {k:np.concatenate([a[k] for a in ls]) for k in keys}
def main():
 d=read('blind',('rt','rules','I','inc','V','F','g','sourcebill','C1','C2','Y','action','price','cA','cN','d','sA','sN','codeA','codeN','first_action','p0','p_process','pA','pN','separation','separation_process','pred_nonzero'));rt=d['rt'];n=len(rt);S=Cluster(rt);a=np.arange(n)[:,None];b=np.arange(2)[None,:];Y=d['Y'].mean(2);half=[d['Y'][:,:,o::2].mean(2) for o in (0,1)];get=lambda v,y=Y:y[a,b,v];m={};acts={};stats={};fore={};kinds=('feedback','ordinary');pool={}
 for k,name in enumerate(kinds):
  I=d['I'][...,k];V=d['V'][...,k];inc=d['inc'][...,k];F=d['F'][...,k];go=d['g'][...,k];f1=d['C1'][...,k];f2=d['C2'][...,k];y0=get(I);y1=get(inc);y2=get(F);win=lambda v:(get(v,half[0])>get(I,half[0]))&(get(v,half[1])>get(I,half[1]));ok1=win(inc);ok2=win(F);yt=d['Y'][a,b,:,V].astype(int)-d['Y'][a,b,:,inc].astype(int);hist=np.stack([(yt==v).mean(-1) for v in (-2,-1,0,1,2)],-1);tar=yt.mean(-1)
  for j,arm in enumerate(ARMS):
   tag=name+'/'+arm;R=d['action'][...,k,j];cost=d['price'][...,k,j];val=get(R);end=f1+f2+cost;assert end.max()<=384
   # Under 128 ticks after the original tie, a verification that took too long cannot change a single earlier tick.
   wait=np.minimum(cost,128);area=y0*f1+y1*f2+y2*cost+(384-end)*val;ok3=win(R);timehit=np.where(ok1,f1,np.where(ok2,f1+f2,np.where(ok3,end,384)));m[tag]=dict(future_per1000=val*1000,area384_per1000=1000*area/384,area128_after_initial_per1000=1000*(wait*y2+(128-wait)*val)/128,all_steps=end,additional_steps=cost,restricted_time=timehit,hit=(ok1|ok2|ok3).astype(int));acts[tag]=R
   ds=d['d'][...,k,j];buy=ds>=0;changed=R!=F;dd=val-y2;stats[tag]=dict(eligible=int(go.sum()),designs=[int((ds==v).sum()) for v in range(5)],natural_only=int((ds==-1).sum()),kept_original_without_more=int((ds==-2).sum()),nonzero_first=int((buy&(d['sA'][...,k,j]!=0)).sum()),changed=int(changed.sum()),better_equal_worse_on_change=[int((changed&c).sum()) for c in (dd>0,dd==0,dd<0)],reach=int((ok1|ok2|ok3).sum()),means={k:S.stat(v) for k,v in m[tag].items()})
   if arm not in ('designed','natural_twice','random','boot','natural_once'):continue
   pp=[d[key][...,k,j,:] for key in ('p0','p_process','pA','pN')];mse=[(p@YV-tar)**2 for p in pp];log=[-(hist*np.log(p.clip(1e-12))).sum(-1) for p in pp];tie=go&buy&(d['sA'][...,k,j]==0);s1=pp[0]@YV;s2=pp[2]@YV
   fore[tag]=dict(eligible=int(go.sum()),MSE_reduction_x1000={nm:S.stat(1000*(mse[0]-v),go) for nm,v in zip(('process','after_first','after_natural'),mse[1:])},logloss_reduction_x1000={nm:S.stat(1000*(log[0]-v),go) for nm,v in zip(('process','after_first','after_natural'),log[1:])},first_ties=int(tie.sum()),process_only_among_ties=S.stat(1000*(mse[0]-mse[1]),tie),signed_before_vs_after_first=int((go&buy&((s1>0)!=(s2>0))).sum()),expected_separation=S.stat(d['separation'][...,k,j],buy),expected_process_separation=S.stat(d['separation_process'][...,k,j],buy),pred_nonzero=S.stat(d['pred_nonzero'][...,k,j],buy),actual_nonzero=S.stat(d['sA'][...,k,j]!=0,buy))
   pool[tag]=mse
 counter={}
 def comp(a0,b0):
  z=m[a0]['future_per1000']-m[b0]['future_per1000'];chg=acts[a0]!=acts[b0];return dict(paired={k:S.stat(v-m[b0][k]) for k,v in m[a0].items()},changed=int(chg.sum()),better_flat_worse_changed=[int((chg&g).sum()) for g in (z>0,z==0,z<0)])
 for k in kinds:
  for lm,rm in ([('designed',x) for x in ('natural_twice','random','natural_once','stop','same_paid_ignore','misread_natural','sign_only','boot','global_fixed','wrong_history','uniform_training')]+[('optional','natural_once'),('optional','natural_twice'),('optional','designed'),('natural_twice','natural_once')]):
   lt=k+'/'+lm;rr=k+'/'+rm;counter[lt+' - '+rr]=comp(lt,rr)
 for z in ('stop','natural_once','natural_twice','random','designed','optional'):
  lt='feedback/'+z;rr='ordinary/'+z;counter[lt+' - '+rr]=comp(lt,rr)
 flows={};opportunities={}
 for k,kind in enumerate(kinds):
  j=ARMS.index('designed');go=d['g'][...,k];first=d['d'][...,k,j];I=d['inc'][...,k];V=d['V'][...,k];F0=d['F'][...,k];other=np.where(F0==I,V,I);g1=(get(other,half[0])>get(F0,half[0]))&(get(other,half[1])>get(F0,half[1]));g2=(get(other,half[0])<get(F0,half[0]))&(get(other,half[1])<get(F0,half[1]));opportunities[kind]=dict(later_stable_room=int((go&g1).sum()),later_stable_wrong_change_possible=int((go&g2).sum()),unresolved_or_equal=int((go&~g1&~g2).sum()))
  for lane in ('designed','natural_twice','global_fixed','wrong_history','random','optional'):
   alt=ARMS.index(lane);change=d['action'][...,k,alt]!=F0
   opportunities[kind][lane]=[int((go&g1&change).sum()),int((go&g2&change).sum())]
   od=d['d'][...,k,alt];md=go&(first!=od);f1=d['first_action'][...,k,j];f2=d['first_action'][...,k,alt];post=d['action'][...,k,j]!=d['action'][...,k,alt]
   flows[kind+'/'+lane]=dict(different_design=int(md.sum()),distinct_receipt_on_changed=int((md&(d['codeA'][...,k,j]!=d['codeA'][...,k,alt])).sum()),distinct_signed_whole_on_changed=int((md&(d['sA'][...,k,j]!=d['sA'][...,k,alt])).sum()),distinct_tentative_action=int((md&(f1!=f2)).sum()),distinct_final_action=int((md&post).sum()),design_table=np.asarray([[int((go&(first==v)&(od==w)).sum()) for w in (-1,0,1,2,3,4)] for v in range(5)]))
 forecasts_compare={}
 for k,kind in enumerate(kinds):
  go=d['g'][...,k];f=pool[kind+'/designed']
  for ky in ('natural_twice','random','boot'):
   other=pool[kind+'/'+ky];forecasts_compare[kind+'/'+ky]={'after_first':S.stat((other[2]-f[2])*1000,go),'after_normal':S.stat((other[3]-f[3])*1000,go)}
 prs={}
 for ph in ('practice','trial'):
  v=read(ph,('rt','d','best','pi','sa','sn','ca','cn','Y'));z=rd(ROOT/ph/'done.json');ct=sum([Counter(m['ct']) for m in z['shards']],Counter());prs[ph]=dict(minutes=(z['utc']-rd(ROOT/ph/'start.json')['utc'])/60,rows=len(v['rt']),eligible_roots=len(set(v['rt'])),physical_ct=ct,designs=np.bincount(v['d'],minlength=5),best_counts=np.bincount(v['best']+1,minlength=6),contrasts=int((v['sa']!=0).sum()),paid_both_steps=int(v['ca'].sum()+v['cn'].sum()),moved_from_greedy=int(np.sum(v['best']!=v['d'])) if ph=='trial' else None)
 dd=rd(ROOT/'random_practice'/'done.json');dose=dict(minutes=(dd['utc']-rd(ROOT/'random_practice'/'start.json')['utc'])/60,counts=sum((Counter(r['ct']) for r in dd['shards']),Counter()));B=rd(ROOT/'blind'/'done.json');total=sum([Counter(s['ct']) for s in B['shards']],Counter());k=0;j=ARMS.index('designed');jj=ARMS.index('natural_twice');jc=ARMS.index('same_paid_ignore');dif=acts['feedback/designed']!=acts['feedback/same_paid_ignore'];imp=m['feedback/designed']['future_per1000']-m['feedback/same_paid_ignore']['future_per1000'];examples={}
 for lab,mask in [('read_change',dif),('read_better',dif&(imp>0)),('read_worse',dif&(imp<0)),('selected_changed_condition',d['d'][...,0,j]>0)]:
  ix=np.argwhere(mask)
  if len(ix):
   i,h=ix[0];aa=d['action'][i,h,0];examples[lab]=dict(i=int(i),b=int(h),root=int(rt[i]),rules=d['rules'][i],before=d['inc'][i,h,0],nom=d['V'][i,h,0],old=d['F'][i,h,0],design=d['d'][i,h,0,j],first_code=d['codeA'][i,h,0,j],first_delta=d['sA'][i,h,0,j],verify_delta=d['sN'][i,h,0,j],mu=[d[x][i,h,0,j]@YV for x in ('p0','p_process','pA','pN')],design_final=aa[j],masked_final=aa[jc],natural_final=aa[jj],future=Y[i,h],bill=d['price'][i,h,0,j])
 out=dict(utc=time.time(),environment_roots=len(set(rt)),cases=n,second_visits_per_lane=int(2*n),root_bootstrap=2500,training=prs,matched_dose=dose,blind_minutes=(B['utc']-rd(ROOT/'blind'/'start.json')['utc'])/60,blind_counts=total,mean_source_bill=S.stat(np.broadcast_to(d['sourcebill'][:,None],(n,2))),models={z:rd(ROOT/z/'lock.json') for z in ('boot_model','learned_model','random_model')},arms=stats,contrasts=counter,choice_flows=flows,opportunities=opportunities,forecast=fore,forecast_comparison=forecasts_compare,examples=examples)
 wr(ROOT/'result.json',out);print(enc({k:out[k] for k in ('environment_roots','cases','blind_minutes')}));print(enc(counter['feedback/designed - feedback/natural_twice']),flush=True)
if __name__=='__main__':main()
