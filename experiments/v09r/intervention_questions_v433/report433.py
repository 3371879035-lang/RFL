"""Matched root summaries. Outcomes never reach the policy. Positive comparisons mean improvement over the named arm."""
from learn433 import *
import gzip
from collections import Counter
O=HERE/'live1';ARM=('choice','masked','random','ordinary')
def packcase(r):
 y=np.asarray(r['held'],int);diff=y[:,0,0]-y[:,1,0];hh=1-np.sign(diff.reshape(4,8).sum(1));values=np.concatenate((np.zeros((32,1,3),int),y),1);r['_H']=hh;r['_y']=values;r['_z']=np.linalg.norm(r['observed'],1)==0;r['_nll']={};r['_acc']={};r['_post']={}
 for s,prob in [('masked',r['net_h']),('choice',r['views']['choice']['after']),('random',r['views']['random']['after'])]:
  p=np.array(prob);r['_nll'][s]=-np.log(np.maximum(p[hh],1e-300));r['_acc'][s]=(np.argmax(p)==hh);r['_post'][s]=p
 return r
def group(rs):
 ids,ii,c=np.unique([r['root'] for r in rs],return_inverse=True,return_counts=True);n=len(rs);N=len(ids)
 def get(x):return np.bincount(ii,weights=np.array(x,float))/c
 def avg(x):return float(get(x).mean())
 rg=np.random.default_rng(433901);boot=rg.integers(N,size=(3000,N)) if N else None
 def inter(x):
  v=get(x);lo,hi=np.quantile(v[boot].mean(1),[.025,.975]);return [float(v.mean()),float(lo),float(hi)]
 out=dict(cases=n,roots=N,by_source=np.bincount([r['i'] for r in rs],minlength=8).tolist(),numbers_are_root_weighted_except_counts=True)
 rarm={};av={};g={};co={};nll={}
 for s in ARM:
  a=np.array([r['acts'][s] for r in rs]);vv=np.array([r['_y'][:,ac,:] for ac,r in zip(a,rs)]);u=vv[:,:,0];go=vv[:,:,1];coll=vv[:,:,2];av[s]=u.mean(1);g[s]=go.mean(1);co[s]=coll.mean(1)
  rec=dict(choose=np.bincount(a,minlength=3).tolist(),net=avg(av[s]),goal=avg(g[s]),collateral=avg(co[s]),first16=avg(u[:,:16].mean(1)),last16=avg(u[:,16:].mean(1)),better_worse_same_original=[int((u.sum(1)>0).sum()),int((u.sum(1)<0).sum()),int((u.sum(1)==0).sum())])
  if s!='ordinary':
   v=np.stack([r['_nll'][s] for r in rs]);nll[s]=v.mean(1);rec.update(nll=avg(nll[s]),block_nll=[avg(v[:,j]) for j in range(4)],accuracy=avg([r['_acc'][s].mean() for r in rs]))
  rarm[s]=rec
 out['arms']=rarm;out['contrasts']={}
 for s in ['masked','ordinary','random']:
  d=av['choice']-av[s];a=np.array([r['acts']['choice']!=r['acts'][s] for r in rs]);dat=dict(net=inter(d),goal=avg(g['choice']-g[s]),collateral=avg(co['choice']-co[s]),changed=int(a.sum()),better_worse_equal_when_changed=[int((d[a]>0).sum()),int((d[a]<0).sum()),int((d[a]==0).sum())]);loo=[]
  for omit in range(8):
   use=np.array([r['i']!=omit for r in rs]);cnt=np.bincount(ii[use],minlength=N);sm=np.bincount(ii[use],d[use],minlength=N);loo.append(float((sm[cnt>0]/cnt[cnt>0]).mean()) if use.any() else None)
  dat['leave_one_source_out_net']=loo
  if s!='ordinary':dat['nll_gain']=inter(nll[s]-nll['choice'])
  out['contrasts'][s]=dat
 a=np.array([r['acts']['choice']!=r['acts']['masked'] for r in rs]);top=np.array([r['_post']['choice'].argmax()!=r['_post']['masked'].argmax() for r in rs]);tabs=np.array([r['views']['choice']['forecast'] for r in rs]);vis=np.array([r['views']['choice']['read']['event'] for r in rs]);h=np.array([r['_H'] for r in rs]);dd=np.stack([r['_y'][:,1:,0].sum(0) for r in rs]);ob=np.array([r['_z'] for r in rs]);sensitive=[]
 for r in rs:
  y=r['_y'][:,:,0];best=int(np.argmax(y[:16].sum(0)));sensitive.append(y[16:,best].mean()-y[16:,r['acts']['masked']].mean())
 out.update(q_counts=np.bincount([r['views']['choice']['j'] for r in rs],minlength=24).tolist(),field_events=np.bincount(vis,minlength=4).tolist(),h_real_counts=np.bincount(h.ravel(),minlength=3).tolist(),pretest_different_nonmissing_modal=int((tabs[:,0,:3].argmax(1)!=tabs[:,2,:3].argmax(1)).sum()),post_mode_changed=int(top.sum()),top_is_tie=int(sum(r['_post']['choice'].argmax()==1 for r in rs)),median_probability_tv=float(np.median([.5*abs(r['_post']['choice']-r['_post']['masked']).sum() for r in rs])),both_paid_net_zero=int(ob.sum()),action_changes_when_zero=int((a&ob).sum()),both_futures_sum_zero=int((dd==0).all(1).sum()),same_future_sum_A_B=int((dd[:,0]==dd[:,1]).sum()),both_ever_non_original=int(sum(np.any(r['_y'][:,1,0]!=0) and np.any(r['_y'][:,2,0]!=0) for r in rs)),agree_two_half_winners=avg([np.sign((r['_y'][:16,1,0]-r['_y'][:16,2,0]).sum())==np.sign((r['_y'][16:,1,0]-r['_y'][16:,2,0]).sum()) for r in rs]),first16_select_for_second16_diag=avg(sensitive),held32_hindsight_ceiling=avg([max(0,*row)/32 for row in dd]),pair_steps=sum(r['paired_steps'] for r in rs),held_steps=sum(r['held_steps'] for r in rs))
 # Did the ex ante accounts actually forecast different, repeatable public observations?
 marg=np.einsum('nh,nhm->nm',np.array([r['prior'] for r in rs]),tabs);ll=lambda v:np.log(np.maximum(1.e-300,v));ar=np.arange(n)
 out['forward_forecast_gain']=inter((ll(tabs[ar[:,None],h,vis[:,None]])-ll(marg[ar,vis])[:,None]).mean(1))
 out['mean_TV_between_A_and_B_read_forecasts']=avg(.5*np.abs(tabs[:,0]-tabs[:,2]).sum(1))
 out['A_B_same_on_every_future_tape']=sum(int(np.array_equal(r['_y'][:,1,0],r['_y'][:,2,0])) for r in rs)
 out['both_unchanged_on_every_future_tape']=sum(int(not np.any(r['_y'][:,1:,0])) for r in rs)
 # Brier uses all three outcomes; lower is better and it is not a policy utility.
 for s in ['choice','masked','random']:
  out['arms'][s]['brier']=avg([((r['_post'][s][None,:]-np.eye(3)[r['_H']])**2).sum(1).mean() for r in rs])
 return out
def case(r):
 a=r['acts'];y=r['_y'].sum(0);return dict(root=r['root'],source=r['i'],track=r['k'],window=r['w'],u=r['u'],pair=r['pair'],sv=r['sv'],actually_tried=r['observed'],score_only_h=r['net_h'],after=r['views']['choice']['after'],score_only_v=r['net_values'],chosen_view=r['views']['choice'],action=a,held32_net_goal_loss=y.tolist(),H8=r['_H'].tolist())
if __name__=='__main__':
 au=read(O/'audit.json');assert au['complete'];rs=[]
 for row in au['workers']:
  f=O/f"verified_{row['i']}.json.gz";assert sha(f)==row['sha']
  with gzip.open(f,'rb') as h:rs.extend(map(packcase,json.load(h)))
 pp=[r for r in rs if r['sv']==1];ss=[r for r in rs if r['sv']==2];p=group(pp);s=group(ss);changed=[r for r in pp if r['acts']['choice']!=r['acts']['masked']]
 delta=lambda r:int(r['_y'][:,r['acts']['choice'],0].sum()-r['_y'][:,r['acts']['masked'],0].sum())
 sample={}
 for key,test in [('advantage',lambda v:v>0),('harm',lambda v:v<0),('different_equal',lambda v:v==0)]:
  q=[r for r in changed if test(delta(r))]
  if q:sample[key]=case(sorted(q,key=lambda r:(-abs(delta(r)),r['root']))[0])
 q=[r for r in pp if r['views']['choice']['read']['event']!=3]
 sample['largest_belief_movement']=case(max(q,key=lambda r:abs(r['_post']['choice']-r['_post']['masked']).sum()));ph=Counter();b=Counter()
 for w in au['workers']:ph.update(w['prefix']);ph.update(w['post']);b.update(w['bills'])
 write(HERE/'result.json',dict(primary=p,secondary=s,examples=sample,physical=ph,paid_eval_steps=b,archive=read(HERE/'external.json'),fit=read(HERE/'fit'/'done.json'),audit=sha(O/'audit.json')))
