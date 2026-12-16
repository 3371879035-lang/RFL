from fit444 import *
from run444 import METH
import csv
def main():
 d=loadnew('blind');au=rd(N/'audit.json');lk=rd(N/'fit'/'lock.json');rt=d['rt'];roots,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);w=1/ct[iv];M=len(roots);n=len(rt);sp=(n,2,2);ar=np.arange(n)[:,None,None];br=np.arange(2)[None,:,None];I=d['inc'][:,None,None];Y=d['y'].mean(2);YI=Y[ar,br,I];V=d['valid'];S=d['s'];Z=d['z'];idx=np.random.default_rng(44422309).integers(M,size=(2400,M));costL=d['lc'];costR=d['rc']
 def mass(x):return np.bincount(iv,weights=np.broadcast_to(x,sp).mean((1,2))*w)
 def stat(x,mask=1,ci=True):
  mask=np.broadcast_to(mask,sp);v=mass(x*mask);de=mass(mask)
  if de.sum()==0:return None
  mu=float(v.sum()/de.sum())
  if not ci:return mu
  ds=de[idx].sum(1);ok=ds>0;return [mu,*np.quantile(v[idx].sum(1)[ok]/ds[ok],[.025,.975]).tolist()]
 def split(x):return {k:stat(x,m) for k,m in [('old_law',br==0),('changed_law',br==1),('both',1)]}
 A={};G={};C={};F={};R={};arms={};csvlines=[]
 for j,method in enumerate(METH):
  p=d['field'][...,j,:];route=d['routes'][...,j];final,c,nom,pre=np.moveaxis(p,-1,0);g=Y[ar,br,final]-YI;av=(1-c/B)*g;after=Y[ar,br,final]-Y[ar,br,pre];cnt=[int((route==i).sum()) for i in range(3)];A[method]=av;G[method]=g;C[method]=c;F[method]=p;R[method]=route
  arms[method]=dict(counts=cnt,rates=[stat(route==k,ci=False) for k in range(3)],billed_query=stat((route>0)*costL+(route==2)*costR),cost=split(c),total_including_source=stat(c+d['ch'][:,None,None]),area=split(av),future=split(g),last_confirm_value=stat(after),changed_by_final=int((final!=pre).sum()),veto=int(((final!=pre)&(final==I)).sum()),approved_by_final=int(((final!=pre)&(final!=I)).sum()))
  for law in (0,1):
   curve=[]
   for h in range(129):
    imp=stat(g*(c<=h),br==law,False);curve.append(imp);csvlines.append([method,law,h,stat(c<=h,br==law,False),imp])
   assert np.isclose(np.mean(curve[:128]),stat(av,br==law,False))
 def compare(a,b,mask=1):
  ct0=np.broadcast_to(mask,sp).astype(bool);da=A[a]-A[b];dg=G[a]-G[b];dc=C[a]-C[b];ac=F[a][...,0]!=F[b][...,0];action=(1-(C[a]+C[b])/(2*B))*dg;clock=-(G[a]+G[b])*dc/(2*B);assert np.allclose(action+clock,da,rtol=1e-11,atol=1.e-14)
  return dict(n=int(ct0.sum()),area=stat(da,ct0),future=stat(dg,ct0),cost=stat(dc,ct0),area_action_part=stat(action,ct0),area_clock_part=stat(clock,ct0),different_route=int(((R[a]!=R[b])&ct0).sum()),different_nom=int(((F[a][...,2]!=F[b][...,2])&ct0).sum()),different_final=int((ac&ct0).sum()),help_tie_hurt=[int((k&ct0).sum()) for k in (dg>0,dg==0,dg<0)],same_future_spent_more=int(((dg==0)&(dc>0)&ct0).sum()),same_future_spent_less=int(((dg==0)&(dc<0)&ct0).sum()))
 pairs=[('joined',b) for b in ('ordinary','trained_on_mask','same_route_mask','one_stage','no_s_response','quarter','only_left','always_full','linked_context','v443_half','v443_buyer')]+[('linked_context','ordinary'),('trained_on_mask','ordinary'),('one_stage','ordinary'),('only_left','ordinary'),('always_full','ordinary'),('only_left','mask_left'),('always_full','mask_full'),('always_full','only_left'),('context_full','context_left'),('quarter','ordinary'),('v443_half','ordinary')]
 comps={a+'__'+b:compare(a,b) for a,b in pairs};rr=R['joined'];select={'initially_queries':compare('joined','ordinary',rr>0),'reads_on_purchased':compare('joined','same_route_mask',rr>0),'right_minus_left_when_continued':compare('always_full','only_left',rr==2),'right_minus_left_when_stopped':compare('always_full','only_left',rr==1),'right_minus_left_otherwise':compare('always_full','only_left',V&(rr==0))};timing_by_law=[compare('joined','ordinary',br==j) for j in (0,1)]
 def quota(name,L,F):
  route=R[name];de=mass(V);p1=mass(route==1);p2=mass(route==2);p=np.array([p1.sum(),p2.sum()])/de.sum();zz=de[idx].sum(1);pboot=[v[idx].sum(1)/zz for v in [p1,p2]]
  def gap(vals):
   v=mass(vals[name]-vals['ordinary']);l=mass((vals[L]-vals['ordinary'])*V);f=mass((vals[F]-vals['ordinary'])*V);mu=(v-p[0]*l-p[1]*f).mean();boots=v[idx].mean(1)-pboot[0]*l[idx].mean(1)-pboot[1]*f[idx].mean(1);return [mu,*np.quantile(boots,[.025,.975])]
  return dict(p_given_valid=p,area=gap(A),future=gap(G),cost=gap(C))
 quota0={m:quota(m,l,f) for m,l,f in [('joined','only_left','always_full'),('linked_context','context_left','context_full'),('one_stage','only_left','always_full'),('quarter','only_left','always_full')]}
 def gains(a,ys):
  p=d['field'][...,METH.index(a),:];g=ys[ar,br,p[...,0]]-ys[ar,br,I];return g,(1-p[...,1]/B)*g
 opportunities={}
 for j,k in enumerate(('future','priced')):
  vals=[]
  for half in (0,1):
   y=d['y'][:,:,half::2,:].mean(2);base=gains('ordinary',y)[j];vals.append([gains(a,y)[j]-base for a in ('only_left','always_full','joined')])
  va=np.array(vals);v=(va>0).all(0);op=(v[0]|v[1])&V;hit=op&v[2];opportunities[k]=dict(opportunities=int(op.sum()),roots=len(np.unique(rt[op.any((1,2))])),left_only=int((v[0]&~v[1]&V).sum()),full_only=int((v[1]&~v[0]&V).sum()),both=int((v[0]&v[1]&V).sum()),asked_under_main=int((op&(rr>0)).sum()),reached=int(hit.sum()),worse_on_both_halves=int(((va[:,2]<0).all(0)).sum()))
 # Existing source copied into two paired regimes; use only actually bought observations to identify behavioral responses.
 same=(d['cp'][:,0]==d['cp'][:,1])&(d['cz'][:,0]==d['cz'][:,1]);valid_tw=V[:,0]&V[:,1];start0=rr[:,0]>0;start1=rr[:,1]>0;assert not ((start0!=start1)&same).any()
 bothstart=start0&start1;after_diff=(rr[:,0]==2)!=(rr[:,1]==2);opposite=bothstart&same&(S[:,0]!=S[:,1]);sameprice=opposite&(costL[:,0]==costL[:,1]);stage=dict(twins=rt.size*2,same_public_initial=int(same.sum()),different_start_with_same_initial=int(((start0!=start1)&same).sum()),different_start=int((start0!=start1).sum()),both_asked=int(bothstart.sum()),changed_second_route=int((bothstart&after_diff).sum()),same_prior_opposite_left_bit=int(opposite.sum()),different_finish_after_opposite=int((opposite&after_diff).sum()),same_prior_opposite_bit_same_bill=int(sameprice.sum()),that_changed_finish=int((sameprice&after_diff).sum()))
 # Where the training and actual forward route disagree: honest selection-conditioned learned bids vs actual full economic effect.
 def bin_eval(score,target,mask):
  if not mask.any():return None
  grid=np.quantile(score[mask],(0,.25,.5,.75,1));bins=np.digitize(score,grid[1:-1],right=True);return [dict(n=int((mask&(bins==k)).sum()),forecast=stat(score,mask&(bins==k),False),real=stat(target,mask&(bins==k))) for k in range(4)]
 post_if_chosen=R['joined']>0;dd=d['bids'][...,0,:];cal=dict(actual_price=stat(costL+costR,V),left_price=stat(costL,V),right_value_predictions_among_asked=bin_eval(dd[...,1],A['always_full']-A['only_left'],post_if_chosen),source_cost=stat(d['ch'][:,None,None]),right_vs_left_all=compare('always_full','only_left',V))
 # Same two future actions, not general terminal prediction. Count each physical observation once in the likelihood ratio.
 aa,bb=np.moveaxis(d['ab'],-1,0);ranks=[ys[ar,br,aa]-ys[ar,br,bb] for ys in (d['y'][:,:,0::2].mean(2),d['y'][:,:,1::2].mean(2))];rank=(ranks[0]+ranks[1])/2;stable=V&(ranks[0]*ranks[1]>0);il=np.maximum(0,S)[...,None];ij=np.maximum(0,2*S+Z)[...,None]
 lp=[np.take_along_axis(d['hypL'][...,h,:],il,axis=-1)[...,0] for h in range(2)];jp=[np.take_along_axis(d['hypJ'][...,h,:],ij,axis=-1)[...,0] for h in range(2)];sgn=np.sign(rank);ls=np.log(lp[0]/lp[1])*sgn;lr=np.log((jp[0]/lp[0])/(jp[1]/lp[1]))*sgn;assert np.allclose(ls+lr,np.log(jp[0]/jp[1])*sgn)
 cal['evidence_about_disputed_action']={k:dict(n=int(mm.sum()),left=stat(ls,mm),additional_right_given_left=stat(lr,mm),joint=stat(ls+lr,mm)) for k,mm in [('stable_two_halves',stable),('stable_a_wins',stable&(rank>0)),('stable_b_wins',stable&(rank<0)),('stable_continued',stable&(rr==2)),('stable_stopped',stable&(rr==1)),('stable_never_asked',stable&(rr==0))]}
 # Primary example chosen by receipt order, not by future result. Use a forced arm only if main never bought.
 eligible=np.argwhere(rr>0);name='joined'
 if not len(eligible):eligible=np.argwhere(V);name='always_full'
 example=None
 if len(eligible):
  ni,bi,ri=map(int,eligible[0]);offset=0
  for meta in rd(N/'blind'/'done.json')['shards']:
   if ni<offset+meta['n']:break
   offset+=meta['n']
  row=-1;visit=-1
  with gzip.open(N/'blind'/f"raw_{meta['i']}.jsonl.gz",'rb') as fp:
   for l in fp:
    ty,data=json.loads(l)
    if ty=='case':row+=1;visit=-1
    if row!=ni-offset:continue
    if ty=='signed':
     visit+=1
     if visit==2*bi+ri:sgn=data
    if visit!=2*bi+ri:continue
    if ty=='open' and data[0]==name:reserve=data
    if ty=='after_left' and data[0]==name:left_dec=data
    if ty=='nominate' and data[0]==name:nom=data
    if ty=='seal' and data[0]==name:
     j=METH.index(name);ex=F[name][ni,bi,ri];hyp=sgn['hyp_left'];example=dict(selection='first main purchase, or first eligible forced example when main never buys',method=name,root=int(rt[ni]),regime=bi,rep=ri,carried=int(d['inc'][ni]),rules=d['rules'][ni],hypotheses=sgn['ab'],test=descriptor(int(d['qi'][ni,bi,ri]),d['rules'][ni]),P_left_one_if_each=[h[1] for h in hyp],P_joint_if_each=sgn['hyp_joint'],nom_by_left=sgn['tables'][0][0]['v'],nom_by_joint=sgn['tables'][0][1]['v'],s=int(S[ni,bi,ri]),z=int(Z[ni,bi,ri]) if R[name][ni,bi,ri]==2 else None,open=reserve,after_left=left_dec,nom=nom,final=ex,ordinary=F['ordinary'][ni,bi,ri],future=Y[ni,bi]);break
     # no use of future outcome to select this example
 csvpath=N/'budget.csv'
 with csvpath.open('x',encoding='utf8',newline='') as ff:
  wri=csv.writer(ff);wri.writerow(['arm','law','budget','complete','future_vs_carry']);wri.writerows(csvlines)
 phases={}
 for ph in ('bank','practice','blind'):
  p=rd(N/ph/'done.json');st=rd(N/ph/'start.json');phases[ph]=dict(seconds=p['utc']-st['utc'],cases=p.get('cases'),counts=sum((Counter(s.get('ct',{})) for s in p['shards']),Counter()))
 out=dict(roots=M,cases=n,visits=int(rr.size),valid=int(V.sum()),unsupported=int((~V).sum()),phases=phases,fit_seconds=lk['seconds'],fit_summary=lk['summary'],arms=arms,comparisons=comps,on_decision=select,by_law=timing_by_law,matched_quota=quota0,opportunities=opportunities,twins=stage,diagnostics=cal,example=example,audit=au,bootstrap=dict(draws=2400,unit='source root',interval='pointwise percentile'),budget_sha=dig(csvpath));wr(N/'result.json',out);print(enc(dict(roots=M,count=arms['joined']['counts'],area=comps['joined__ordinary']['area'],future=comps['joined__ordinary']['future'],cost=comps['joined__ordinary']['cost'],quota=quota0['joined'])),flush=True)
if __name__=='__main__':main()
