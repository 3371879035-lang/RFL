from public434 import *
import gzip
from collections import Counter
OUT=HERE/'live1';AR=('chosen','uniform','chosen_terminal','no_pair','ordinary_chosen','ordinary_uniform','ordinary_two')
def setup(r):
 v=VEC[np.array(r['held'])];n=len(v);H=(1+np.sign(v.reshape(4,8,4).sum(1))).astype(int);y=np.concatenate((np.zeros((n,1,2)),v.reshape(n,2,2)),1);ac=r['locked']['acts'];val={a:y[:,s,:].mean(0) for a,s in ac.items()};h={a:np.asarray(r['locked'][a]['h']) for a in ('chosen','uniform')};h['chosen_terminal']=np.asarray(r['locked']['chosen']['term_h']);h['no_pair']=np.array(r['locked']['prior']);lp=lambda v:np.log(np.maximum(v,1e-300));score=lambda p:-lp(p[np.arange(4)[None,:],H]);nll={a:score(p) for a,p in h.items()};r['_y']=y;r['_H']=H;r['_hs']=h;r['_val']=val;r['_nll']=nll;wr={};pri=h['no_pair']
 for a in ('chosen','uniform'):
  p=r['views'][a];ax=p['axis'];z,m=r['all_receipts'][str(p['d'])];ev=(m//4 if ax<2 else m%4);te=1+int(np.sign(VEC[z,ax]));h0=H[:,ax];fa=np.array(p['forecast_process']);ft=np.array(p['forecast_terminal']);p0=np.array(p['pre_prob_process']);q0=np.array(p['pre_prob_terminal']);support=pri[ax]
  def contrast(f):
   # prior-weighted distance from the marginal pretest forecast, so barely possible explanations cannot dominate it.
   return float(.5*(support[:,None]*abs(f-(support@f)[None,:])).sum())
  wr[a]=dict(axis=ax,receipt=[z,m],event=ev,terminal_sign=te,focused_nll_gain=float((nll['no_pair']-nll[a])[:,ax].mean()),process_forward=float(lp(fa[h0,ev]).mean()-lp(p0[ev])),terminal_forward=float(lp(ft[h0,te]).mean()-lp(q0[te])),process_TV=contrast(fa),terminal_TV=contrast(ft),post_mode_changed=bool(pri[ax].argmax()!=h[a][ax].argmax()),pre_modal=bool(fa[0].argmax()!=fa[2].argmax()))
 r['_w']=wr
 return r
def group(rs):
 n=len(rs);ids,ii,nc=np.unique([r['root'] for r in rs],return_inverse=True,return_counts=True);N=len(ids);ix=np.random.default_rng(434709).integers(N,size=(4000,N))
 def by(x):return np.bincount(ii,weights=np.array(x,float))/nc
 def avg(x):return float(by(x).mean())
 def ci(x):
  v=by(x);lo,hi=np.quantile(v[ix].mean(1),[.025,.975]);return list(map(float,(v.mean(),lo,hi)))
 aa={};allv={};score={}
 for a in AR:
  act=np.array([r['locked']['acts'][a] for r in rs]);vals=np.array([r['_val'][a] for r in rs]);v=vals[:,0]-vals[:,1];allv[a]=v;pp=('chosen' if a in ('chosen_terminal','ordinary_chosen','no_pair') else 'uniform' if a=='ordinary_uniform' else a);steps=np.array([r['price'][pp] for r in rs]);stat=dict(acts=np.bincount(act,minlength=3).tolist(),net=avg(v),goal=avg(vals[:,0]),loss=avg(vals[:,1]),steps=int(steps.sum()),mean_steps=float(steps.mean()))
  if a in rs[0]['_nll']:
   score[a]=np.array([r['_nll'][a].mean() for r in rs]);stat['nll']=avg(score[a]);stat['correct']=avg([(r['_hs'][a].argmax(1)[None,:]==r['_H']).mean() for r in rs])
  aa[a]=stat
 cs={}
 for a in AR[1:]:
  d=allv['chosen']-allv[a];different=np.array([r['locked']['acts'][a]!=r['locked']['acts']['chosen'] for r in rs]);stat=dict(net=ci(d),changed=int(different.sum()),better_worse_flat=[int((d[different]>0).sum()),int((d[different]<0).sum()),int((d[different]==0).sum())],goal=aa['chosen']['goal']-aa[a]['goal'],loss=aa['chosen']['loss']-aa[a]['loss'])
  if a in score:stat['nll_gain']=ci(score[a]-score['chosen'])
  cs[a]=stat
 wsum={};cls={}
 for a in ('chosen','uniform'):
  wr=[r['_w'][a] for r in rs];wsum[a]=dict(focus=np.bincount([v['axis'] for v in wr],minlength=4).tolist(),events=np.bincount([v['event'] for v in wr],minlength=4).tolist(),predicted_info=avg([r['views'][a]['info'] for r in rs]),process_forward=ci([v['process_forward'] for v in wr]),terminal_forward=ci([v['terminal_forward'] for v in wr]),focus_gain=ci([v['focused_nll_gain'] for v in wr]),process_tv=avg([v['process_TV'] for v in wr]),terminal_tv=avg([v['terminal_TV'] for v in wr]),unresolved=int(sum(r['_hs'][a][v['axis']].argmax()==1 for r,v in zip(rs,wr))),different_modals=sum(int(v['pre_modal']) for v in wr),focus_post_change=sum(int(v['post_mode_changed']) for v in wr))
  # Distinguish an effect in the deliberately revisited situation from a recurrent effect across new perturbations.
  rep=[]
  for r,v in zip(rs,wr):
   if v['terminal_sign']==1:continue
   sg=v['terminal_sign'];h=r['_H'][:,v['axis']];rep.append([np.mean(h==sg),np.mean(h==1),np.mean(h==2-sg)])
  wsum[a]['nonzero_focused_single_trial']=len(rep);wsum[a]['later_same_tie_opposite']=np.mean(rep,0).tolist() if rep else None
  pool=[(r,r['clauses'][a]) for r in rs if r['clauses'][a] is not None];ev=[(r,v) for r,v in pool if v['probe'][1]];P=np.array([v['probe'] for r,v in ev]) if ev else np.empty((0,5),int);fb=[np.array(v['future']) for r,v in ev]
  cls[a]=dict(eligible=len(pool),ineligible=n-len(pool),triggered=int(P[:,0].sum()),exact=len(ev),public_changed=int((P[:,2]==2).sum()),any_endpoint_changed=int(np.any(P[:,3:]!=0,1).sum()),future_ever_changed=sum(int(np.any(f[f[:,1]==1,3:]!=0)) for f in fb),future_exact_discrepant=sum(int((f[:,1]==0).sum()) for f in fb),goal_inc=int((P[:,3]>0).sum()),goal_dec=int((P[:,3]<0).sum()),loss_inc=int((P[:,4]>0).sum()),loss_dec=int((P[:,4]<0).sum()))
 sel=np.array([r['views']['chosen']['d']!=r['views']['uniform']['d'] for r in rs]);rec0=np.array([r['_w']['chosen']['receipt'] for r in rs]);rec1=np.array([r['_w']['uniform']['receipt'] for r in rs])
 gap={key:ci(allv[a]-allv[b]) for key,a,b in [('choosing_test','chosen','uniform'),('using_same_uniform_evidence','uniform','ordinary_uniform'),('one_regular_minus_two','ordinary_uniform','ordinary_two')]}
 assert abs(sum(v[0] for v in gap.values())-cs['ordinary_two']['net'][0])<1e-12
 return dict(n=n,roots=N,arms=aa,comparisons=cs,questions=wsum,clause=cls,decomposition=gap,different_route=int(sel.sum()),different_receipt=int((rec0!=rec1).any(1).sum()),different_terminal=int((rec0[:,0]!=rec1[:,0]).sum()),at_least_one_baseline_difference=sum(int(r['unique_scout_features']>1) for r in rs),mixed_baseline_success=sum(int(len({bool(x&r['g']) for x in r['scout_bits']})>1) for r in rs),all_future_equal_original=sum(int(not np.any(r['_y'][:,1:]!=0)) for r in rs),physical_held_steps=sum(r['held_steps'] for r in rs))
def brief(r,which='chosen'):
 nm=which;v=r['views'][nm];ax=v['axis'];cl=r['clauses'][nm];y=r['_y'].sum(0);a=r['locked']['acts'];return dict(root=r['root'],source=[r['i'],r['k'],r['w'],r['u']],goal=r['g'],original_terminals=r['scout_bits'],chosen_view={t:v[t] for t in ('d','axis','info','forecast_process','forecast_terminal')},uniform_scene=r['views']['uniform']['d'],read=r['_w'][nm],prior=r['locked']['prior'][ax],after=r['_hs'][nm][ax].tolist(),acts=a,paid_steps=r['price'],future_goal_and_loss=y.tolist(),clause=None if cl is None else dict(rule=cl['rule'],controller_pair=[cl['small'],cl['large']],probe=cl['probe'],future_component_sum=np.sum(np.array(cl['future'])[:,3:],0).tolist()))
if __name__=='__main__':
 au=read(OUT/'audit.json');assert au['complete'];rr=[]
 for r in au['workers']:
  f=OUT/f"verified_{r['i']}.json.gz";assert sha(f)==r['sha']
  with gzip.open(f,'rb') as fh:rr.extend(map(setup,json.load(fh)))
 pp=[r for r in rr if r['sv']==1];ss=[r for r in rr if r['sv']==2];pri=group(pp);sec=group(ss);ph=Counter();work=Counter()
 for w in au['workers']:ph.update(w['prefix']);ph.update(w['post']);work.update(w['work'])
 examples={};delta=lambda r:(r['_val']['chosen']-r['_val']['uniform'])@[1,-1];cases=[r for r in pp if r['locked']['acts']['chosen']!=r['locked']['acts']['uniform']]
 for nm,cmp in [('improved',lambda d:d>0),('harmed',lambda d:d<0),('equal',lambda d:d==0)]:
  vv=[r for r in cases if cmp(delta(r))]
  if vv:examples[nm]=brief(sorted(vv,key=lambda r:(-abs(delta(r)),r['root']))[0])
 vv=[r for r in pp if r['clauses']['chosen'] and r['clauses']['chosen']['probe'][1] and all(x[1] for x in r['clauses']['chosen']['future']) and np.any(r['clauses']['chosen']['probe'][3:])];vv.sort(key=lambda r:r['root'])
 if vv:examples['one_clause']=brief(vv[0])
 write(HERE/'result.json',dict(main=pri,secondary=sec,examples=examples,physical=ph,work=work,training=read(HERE/'fit'/'done.json'),audit=sha(OUT/'audit.json'),external=read(HERE/'external.json')))
