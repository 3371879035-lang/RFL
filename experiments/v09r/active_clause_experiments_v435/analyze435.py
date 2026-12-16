"""A fixed-case analysis of purchased evidence; downstream checks remain outside the actor."""
from env435 import HOME,rd,wr,digest,DECODE,Counter,EDGES
from decide435 import BRANCH
import json,gzip,numpy as np
def log(x):return np.log(np.maximum(x,1e-30))
def proc(ev):return ['没有改动请求','改了请求，两步内未见状态差','两步内观察到状态差','无共有后继'][int(ev)//3]
def row(r):
 tz=np.array(r['Z']);tc=np.array(r['C']);zobs={int(k):v for k,v in r['z'].items()};plan=r['ticket'];pre=plan['prior'];q=plan['hypotheses'];h=(tz.reshape(4,8,2,2)//12!=4).any(1)@np.array([1,2]);ys=np.concatenate([np.zeros((32,1,2),int),DECODE[tc]],axis=1);sums=ys.sum(0);value=ys.mean(0);ax=np.arange(2)[None,:];metrics={};examples={};locks=r['locks'];pros=r['pros']
 def nll(pr):return float(-log(np.array(pr['h'])[ax,h]).mean())
 for name in BRANCH:
  a=locks[name];p=pros[name];v=p['nom'];act=a['act'];g,l=value[act];m=dict(g=float(g),l=float(l),net=float(g-l),steps=sum(a['steps']),nom=v,act=act)
  m['practice_g'],m['practice_l']=r['practice'][name]
  if name!='repeat':
   preliminary=v if p['after']['uv'][v-1]>0 else 0;pd=value[preliminary];m.update(pre=nll(pre),after=nll(p['after']),final=nll(a['final']),confirm_change=int(act!=preliminary),confirm_gain=m['net']-float(pd[0]-pd[1]))
  metrics[name]=m
 ng={}
 for name in ('chosen','uniform'):
  d=plan[name];j=d//2;z=zobs[d];end,m=divmod(z,12);P=np.array(q[d]['joint_given_h']).reshape(4,9,12);hp=np.array(q[d]['h']);pm=P.sum(1);py=P.sum(2);base=np.einsum('h,hym->ym',hp,P);hh=h[:,j];only=np.isin(hh,[1,2]);p12=hp[1:3];p12=p12/p12.sum();bm=p12[0]*P[1]+p12[1]*P[2];bf=lambda x:float(x.mean())
  lg=log(P[hh,end,m])-log(py[hh,end])-log(base[end,m])+log(base[end].sum())
  cond12=log(P[hh,end,m])-log(py[hh,end])-log(bm[end,m])+log(bm[end].sum());pmod=pm.reshape(4,4,3).sum(2);true=np.bincount(hh,minlength=4)
  pp=pros['active' if name=='chosen' else 'uniform']['after']['h'][j]
  ng[name]=dict(d=d,info=q[d]['info'],read=z,proc=int(m//3),opp=int(m%3)-1,edge_nonzero=int(end!=4),H=true.tolist(),pred_h=hp.tolist(),post=pp,modals=[int(pm[i].argmax()) for i in (1,2)],coarse=[int(pmod[i].argmax()) for i in (1,2)],pm=pm[[1,2]].tolist(),pm_tv=float(np.abs(pm[1]-pm[2]).sum()/2),forward_m=bf(log(pm[hh,m])-log(base.sum(0)[m])),forward_y=bf(log(py[hh,end])-log(base[end].sum())),given_y=bf(lg),conditional12_sum=float(cond12[only].sum()),conditional12_n=int(only.sum()),mode_update=int(hp.argmax()!=np.argmax(pp)),post_zero=int(np.argmax(pp)==0),modal_agrees=int((np.array(pp).argmax()==hh).sum()),prior_agrees=int((hp.argmax()==hh).sum()),nonzero_blocks=int((hh!=0).sum()))
 active=metrics['active'];r0=dict(root=r['root'],track=r['k'],source=r['i'],rules=r['rules'],ties=r['ties'],d=ng['chosen']['d'],uniform=ng['uniform']['d'],question=ng['chosen'],prior=pre['uv'],nom=active['nom'],chosen_posterior=pros['active']['after']['uv'],confirmation=r['verify'][str(active['nom'])],after_confirm=locks['active']['final']['uv'],actuals={a:metrics[a]['act'] for a in BRANCH},held_totals=sums.tolist(),held_scope=h.tolist())
 return dict(root=r['root'],m=metrics,q=ng,ex=r0,zero=int(not np.any(ys[:,1:])),scope=list(np.bincount(h.ravel(),minlength=4)),same_pair=int(EDGES[ng['chosen']['d']]==EDGES[ng['uniform']['d']]),joint_diff=int(ng['chosen']['read']!=ng['uniform']['read']))
def run():
 o=HOME/'field';au=rd(o/'audit.json');rs=[]
 for k in au['workers']:
  p=o/f"verified_{k['i']}.json.gz";assert digest(p)==k['sha']
  with gzip.open(p,'rb') as f:rs.extend(map(row,json.load(f)))
 ids,ii,nc=np.unique([r['root'] for r in rs],return_inverse=True,return_counts=True);N=len(ids);ix=np.random.default_rng(435741).integers(N,size=(3000,N))
 def per(x):return np.bincount(ii,weights=np.asarray(x,float))/nc
 def avg(x):return float(per(x).mean())
 def ci(x):
  a=per(x);lo,hi=np.quantile(a[ix].mean(1),[.025,.975]);return list(map(float,(a.mean(),lo,hi)))
 def counts(x,n):return np.bincount(np.array(x,int),minlength=n).tolist()
 def conditional(num,den):
  na=per(num);da=per(den);a=da[ix].mean(1);b=na[ix].mean(1);ok=a>0
  if not ok.any():return None
  lo,hi=np.quantile(b[ok]/a[ok],[.025,.975]);return list(map(float,(na.mean()/da.mean(),lo,hi)))
 arms={};diff={};qsum={}
 for name in BRANCH:
  mm=[r['m'][name] for r in rs]
  arms[name]={k:avg([s[k] for s in mm]) for k in ('g','l','net')};arms[name].update(steps=sum(s['steps'] for s in mm),actions=counts([s['act'] for s in mm],4),nominations=counts([s['nom'] for s in mm],4))
  arms[name]['practice_goal']=avg([s['practice_g'] for s in mm]);arms[name]['practice_loss']=avg([s['practice_l'] for s in mm])
  if name!='repeat':
   arms[name].update({k:avg([s[k] for s in mm]) for k in ('pre','after','final')});ch=[s['confirm_gain'] for s in mm if s['confirm_change']];arms[name].update(confirm_reversed=len(ch),confirm_win_lose_tie=[sum(z>0 for z in ch),sum(z<0 for z in ch),sum(z==0 for z in ch)],confirmation_net=ci([s['confirm_gain'] for s in mm]))
  if name=='active':continue
  all0=[r['m']['active'] for r in rs];z=[a['net']-b['net'] for a,b in zip(all0,mm)];di=[d for a,b,d in zip(all0,mm,z) if a['act']!=b['act']]
  diff[name]=dict(net=ci(z),goal=ci([a['g']-b['g'] for a,b in zip(all0,mm)]),loss=ci([a['l']-b['l'] for a,b in zip(all0,mm)]),changed=len(di),better_worse_flat=[sum(d>0 for d in di),sum(d<0 for d in di),sum(d==0 for d in di)])
  diff[name]['practice_goal']=ci([a['practice_g']-b['practice_g'] for a,b in zip(all0,mm)]);diff[name]['practice_loss']=ci([a['practice_l']-b['practice_l'] for a,b in zip(all0,mm)])
  if name!='repeat':diff[name].update(post_scope_loss_gain=ci([b['after']-a['after'] for a,b in zip(all0,mm)]),final_scope_loss_gain=ci([b['final']-a['final'] for a,b in zip(all0,mm)]))
 for nm in ('chosen','uniform'):
  qs=[r['q'][nm] for r in rs];den=[q['conditional12_n'] for q in qs];su=[q['conditional12_sum'] for q in qs]
  qsum[nm]=dict(edges=counts([q['d'] for q in qs],4),witness=counts([q['proc'] for q in qs],4),other_opportunity=counts([q['opp']+1 for q in qs],3),actual_different_endpoint=sum(q['edge_nonzero'] for q in qs),future_classes=np.sum([q['H'] for q in qs],axis=0).tolist(),modal_split=sum(q['modals'][0]!=q['modals'][1] for q in qs),coarse_modal_split=sum(q['coarse'][0]!=q['coarse'][1] for q in qs),process_tv=avg([q['pm_tv'] for q in qs]),mean_expected_info=avg([q['info'] for q in qs]),forecast_process=ci([q['forward_m'] for q in qs]),forecast_endpoint=ci([q['forward_y'] for q in qs]),forecast_process_over_terminal=ci([q['given_y'] for q in qs]),two_explanations_increment=conditional(su,den),only_one_background_blocks=sum(den),only_one_background_cases=sum(d>0 for d in den),only_one_background_roots=len({r['root'] for r,q in zip(rs,den) if q>0}),belief_mode_change=sum(q['mode_update'] for q in qs),prior_hit=sum(q['prior_agrees'] for q in qs),post_hit=sum(q['modal_agrees'] for q in qs))
 def add_example(key,pred):
  rr=[r for r in rs if pred(r)]
  if rr:examples[key]=min(rr,key=lambda x:(x['root'],x['ex']['source'],x['ex']['track']))['ex']
 examples={};add_example('one_switch_with_endpoint_and_conditional_effect',lambda r:r['q']['chosen']['edge_nonzero'] and r['q']['chosen']['conditional12_n']>0 and r['q']['chosen']['modals'][0]!=r['q']['chosen']['modals'][1]);add_example('companion_opportunity_changed',lambda r:r['q']['chosen']['opp']!=0 and r['q']['chosen']['edge_nonzero']);add_example('receipt_helped',lambda r:r['m']['active']['net']>r['m']['masked']['net']);add_example('receipt_hurt',lambda r:r['m']['active']['net']<r['m']['masked']['net']);add_example('confirmation_corrected',lambda r:r['m']['active']['confirm_gain']>0);add_example('confirmation_misled',lambda r:r['m']['active']['confirm_gain']<0)
 # Process contribution when diagnostic endpoints are fixed, and value of test selection when the chosen edge differs.
 mask=[r['q']['chosen']['d']!=r['q']['uniform']['d'] for r in rs];wd=[r for r,b in zip(rs,mask) if b];counter=Counter();ew=rd(o/'done.json');hw=rd(HOME/'experience'/'done.json')
 for s in ew['workers']:counter.update(s['stats'])
 training=Counter()
 for s in hw['workers']:training.update(s['counts'])
 vv=dict(cases=len(rs),roots=N,arms=arms,compared_to_active=diff,questions=qsum,scope_total=np.sum([r['scope'] for r in rs],axis=0).tolist(),all_programs_tied_32=sum(r['zero'] for r in rs),different_design=len(wd),different_receipt_on_different_design=sum(r['joint_diff'] for r in wd),examples=examples,train_counts=training,field_counts=counter,training=rd(HOME/'fit'/'done.json'),split=rd(HOME/'fit'/'start.json'),held_steps=sum(r['held']['steps'] for r in au['workers']),audit=digest(o/'audit.json'))
 wr(HOME/'result.json',vv)
if __name__=='__main__':run()

