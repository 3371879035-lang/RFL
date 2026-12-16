"""No simulator calls. Rebuild ticket chronology, per-fork observations, decisions, terminal outcomes and budgets."""
import sys
# Windows spawn imports this stored-only reader one level deeper than the native launcher.
sys.setrecursionlimit(max(3000,sys.getrecursionlimit()))
from trial432_delivery import *
from read419 import opening,verify_trip,fresh
from audit427 import endpoints
import feature430 as observed_feature
def rawpay(R,k,r,zz,ps,t,lo,hi,chosen,stage,route=None):
 b,lb=R[k,zz[0]];ref,lf=R[k,zz[1]];assert b[2]=='episode' and ref[2]=='ref' and b[4:6]==ref[4:6]==[r['h'],t] and b[1]==ref[1]==stage and lo<lb<lf<hi;assert set(zz[2])==set(map(str,chosen))
 cost=[];codes=[]
 for tar in chosen:
  e,le=R[k,zz[2][str(tar)]];assert lf<le<hi and e[1]==stage and e[4:7]==b[4:7]
  if route is not None:assert lf<route<le
  law=[r['opts'][i] for i in ps[tar]];assert (e[2]=='edit' and law==[e[7:10]]) or (e[2]=='whole' and e[7]==law)
  if e[2]=='edit':
   tt,fr,to=law[0];fire=tt<len(b[10]) and b[10][tt]==fr;assert bool(e[10])==fire
   if not fire:assert e[11]==b[8] and e[12]==b[9]
  else:
   mt={l[0]:l[1:] for l in law};hits=0
   for tt,fr,to in e[8]:
    assert tt in mt and to==(mt[tt][1] if fr==mt[tt][0] else fr);hits+=int(fr!=to)
   if not hits:assert e[9]==b[8] and e[10]==b[9]
  a=endpoints(R,k,zz,tar,r['g']);codes.append(paircode(a[5],a[6],a[0]));cost.append(steps(e))
 return codes,cost,steps(b)+steps(ref)
def verify_source(i):
 o=P32/'blind2';N,M,C,R,W,eq,rf,mi=models();B=eq[0];bb=Archive(rf);fm=read(P29/'fit'/'model.json');hist=Rehearsal();net=Net();scale=read(P30/'cal'/'fit.json')['scale'];heads=read(P31/'fit'/'model.json');nn32=ProcessNet();f32=read(P32/'fit'/'model.json');ce=np.asarray(read(P32/'data'/'prototypes.json')['centres']);beta=fm['beta'];ct=Counter();ph=Counter();bill=Counter();roots=set();rows=[];precision=dict(reads=0,single_flips=0,max_single_post=0.,max_native_post=0.,max_single_likelihood=0.)
 for w in range(WINS):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';raw,marks,dr,g,cs,n,pb,pre=opening(fo,i,k,w,False,'blind',N,M);ct.update(n);ph.update(pb);bill.update(pre);roots.update(r['rt'] for r in dr['rows'].values());pp={u:p for u,p in public_batch(cs,g,M,C,R,W,B).items() if not cs[u]['inc']}
   one=lambda t:next((l,a[1]) for l,a in marks if a[0]==t);events=lambda t:{a[1]:(l,*a[2:]) for l,a in marks if a[0]==t}
   l4,s4=one('ask4');l5,s5=one('ask5');l6,s6=one('forecasts67');l7,s7=one('ask7');l8,pr8=one('predict_before_any_eighth');l9,pr9=one('predict_ninth_before_target');lock,dec=one('lock_before_eval');end,fin=one('end432')
   seal,tks=one('seal_actions_and_test_predictions431');commit,plans=one('commit_retest_process432');rt10=events('r10_432');msgs=events('actual_retest_reads432');assert l9<seal<commit<lock and set(tks)==set(pr8)==set(rt10)==set(plans)==set(msgs)=={u for u,r in dr['rows'].items() if 't10' in r}
   o4,o5,o6,o7,c8,o8,o9=[events(nm) for nm in ('r4','r5','r6','r7','commit_route_before_either_probe','bench8','r9')]
   asks_seen=events('precommit_process430');witness_seen=events('one_prechosen_read_per_fork');assert set(asks_seen)==set(witness_seen)==set(pr8)
   assert one('fund19')[0]<l4<l5<l6<l7<l8<l9<lock<end and set(s4)==set(s5)==set(pp)==set(o4)==set(o5) and set(s6)==set(s7)==set(dec)==set(o6)==set(o7) and set(c8)==set(o8)==set(o9)==set(pr8)==set(pr9) and fin==len(dec)
   assert {u for u,r in dr['rows'].items() if 't8' in r or 't9' in r}==set(pr8) and {u for u,r in dr['rows'].items() if 'held' in r}==set(s6)
   for u,p in pp.items():
    r=dr['rows'][u];dd=cs[u];rg=raw[int(u.split(':')[0])];ps=dd['ps'];ta=dd['tar'];jj=ta[p['J']];t=r['t4'];a4,k4=o4[u];rc=verify_trip(rg,k,r,t,ps,4,l4,a4,'prefix4_432');assert a4<l5 and s4[u]==p['J'] and set(rc)=={jj} and token(t,jj)==k4;bill['prefix4']+=rc[jj];v=initial424(eq,p,k4,process(t,jj),0);assert v==s5[u]
    q=v['q'];idx=p['s'] if not q else 1-p['s'];tar=ta[idx];ars=[tar,ta[1-idx]];a5,k5,bb0=o5[u];t=r['t5'];rc=verify_trip(rg,k,r,t,ps,5,l5,a5,'prefix5_432');assert a5<l6 and set(rc)=={tar} and k5==token(t,tar);bill['prefix5']+=rc[tar];x5=process(t,tar);b=disposition(v,k5,x5,B);assert bb0==b['b'];sv=choose_stratum(b,public_coin(i,w,k,u));ct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']));assert bool(sv)==(u in s6)
    if not sv:continue
    e=emb1(B,dd);c=forecast_seal(rf.issue(e,p['j'],k4,q,k5,x5,b['m']),rf,mi);rule=rf.rules[c['rule']];total=int(v['sum_before']+DU[k5]);assert s6[u]==dict(target=tar,contrast=ars[1],stratum=sv,total=total,process=c) and s7[u]==tar
    a6,k6,x6,fs=o6[u];t=r['t6'];rc=verify_trip(rg,k,r,t,ps,6,l6,a6,'first_whole432');assert a6<l7 and set(rc)=={tar} and k6==token(t,tar) and x6==int(event(process(t,tar),rule)) and fs==second_forecast(c,k6,x6);bill['t6']+=rc[tar]
    a7,k7,x7,old=o7[u];t=r['t7'];rc=verify_trip(rg,k,r,t,ps,7,l7,a7,'second_whole432');assert a7<l8 and set(rc)=={tar} and k7==token(t,tar) and x7==int(event(process(t,tar),rule)) and old==action(c,k6,x6,k7,x7,mi,total);bill['t7']+=rc[tar]
    tie=bool(DU[k6]==DU[k7]==0);assert tie==(u in pr8);row=dict(i=i,k=k,w=w,u=u,root=r['rt'],g=r['g'],stratum=sv,tie=tie,process_status=old['status'],before=dict(old=old['keep']['full'],ordinary=old['keep']['ordinary']),target=tar,contrast=ars[1])
    if tie:
     row['process_forecast']=dict(wording=c['wording'],before6=c['mode_forecasts'],before7=fs['next_by_hypothesis'],actual67=[x6,x7],eligible=c['can'],posterior=old['posterior'],winner=old['winner'])
     desc=(e,r['g'],p['j'],q,k4,k5,c);post=old['posterior'] if old['winner'] is not None else c['pr'];loc=bb.local(*desc,post);card=card429(loc,desc,post,old,mi,fm,hist,public_coin(i,w,k,u,4288));assert card==pr8[u];rt,b8,bsid,ch=c8[u];eo,codes=o8[u];assert l8<rt<eo<l9 and bsid==r['t8'][0] and b8==rg[k,bsid][0][8];route={name:card['choose'][name][b8] for name in METHODS};assert route==ch
     la,asks=asks_seen[u];lm,witnesses=witness_seen[u];assert rt<la<eo<lm<l9 and rg[k,r['t8'][1]][1]<rt
     zz,cost,base=rawpay(rg,k,r,r['t8'],ps,8,l8,eo,ars,'trial8_432',la);assert codes=={str(ii):z for ii,z in enumerate(zz)};bill.update(t8shared=base,t8physical_interventions=sum(cost));assert all(z%16//4==b8 for z in zz)
     en9,z9=o9[u];assert l9<en9<seal;rs9,cs9,base9=rawpay(rg,k,r,r['t9'],ps,9,l9,en9,[tar],'trial9_432');assert rs9==[z9];pay9=cs9[0]+base9;bill['t9']+=pay9
     forks={};risks={};jointread={};advanced={};details={}
     for opt in (0,1):
      sx=str(opt);ask=choose_read(net,e,r['g'],q,opt,b8,loc,public_coin(i,w,k,u,4305+opt)%24);assert ask==asks[sx] and ask['choice']['j']==int(np.argmax(ask['scores']));w0=witnesses[sx];rb=rg[k,r['t8'][0]][0];rv,lv=rg[k,r['t8'][2][str(ars[opt])]];assert la<lv<eo
      bt,sub=tracepair(rb);vt,vs=tracepair(rv);firstdiff=next((i0 for i0 in range(min(len(sub),len(vs))) if sub[i0]!=vs[i0]),None)
      for key0 in ('choice','random'):
       jj=ask[key0]['j'];at=None if firstdiff is None else firstdiff+1+jj//8
       if at is not None and at<min(len(bt),len(vt)):
        col=jj%8+1;bv=bt[at][0][col];vv=vt[at][0][col];wcheck={'t':at,'base':bv,'acted':vv,'event':(0 if vv<bv else 2 if vv>bv else 1)}
       else:wcheck={'t':at,'base':None,'acted':None,'event':3}
       assert wcheck==w0[key0]
      first,later=after8(loc,opt,zz[opt]);early=next_read(net,desc,opt,zz[opt],ask,w0,first,later,loc,scale);assert dict(seen=first,L9=later.tolist(),mid=early)==pr9[u][str(opt)]
      details[sx]={t0:dict(j=ask[t0]['j'],score=ask[t0]['conditional_information'],base_forecast=ask[t0]['by_K'],realized_z8_forecast=ask[t0]['at_each_z8'][ask['receipt_codes'].index(zz[opt])],seen=w0[t0],p8=early[t0]['p8'],logL8=early[t0]['logL8']) for t0 in ('choice','random')}
      a=result9(first,later,z9,loc,opt,old,mi,beta);forks[str(opt)]=a;adv=finish_read(a,early,z9,loc,scale);advanced[sx]=adv
      for key0 in ('choice','random'):
       obs0=details[sx][key0];m0=obs0['seen']['event'];J=obs0['j'];zmenu=early[key0]['conditioned_z9'];jz=zmenu.index(z9)
       cell=net.tables(e,r['g'],q,opt,zz[opt],np.array(zmenu))[jz,:,J,:];single=net.tables(e,r['g'],q,opt,zz[opt],z9)[0,:,J,:];assert np.array_equal(conditional_logs(cell,m0),early[key0]['logL9'][jz])
       p0=np.asarray(a['r9']['full']);con=p0.copy() if m0==3 else p0*(cell[:,m0]/cell[:,:3].sum(1))**scale;con=con/con.sum();p1=p0.copy() if m0==3 else p0*(single[:,m0]/single[:,:3].sum(1))**scale;p1=p1/p1.sum();assert np.allclose(con,adv[key0]['p'],rtol=1e-11,atol=1e-12) and np.isclose(adv[key0]['value'],a['value']+(con-p0)@loc.u[:,0])
       v1=apply_process(p0,loc.u[:,0],a['value'],conditional_logs(single,m0),scale);precision['reads']+=1;precision['single_flips']+=int(v1['keep']!=adv[key0]['keep']);precision['max_single_post']=max(precision['max_single_post'],float(np.max(abs(p1-adv[key0]['p']))));precision['max_native_post']=max(precision['max_native_post'],float(np.max(abs(con-adv[key0]['p']))));precision['max_single_likelihood']=max(precision['max_single_likelihood'],float(np.max(abs(cell-single))))
       if m0==3:assert adv[key0]['p']==a['r9']['full'] and adv[key0]['keep']==a['full']
       obs0['L9_given_z8z9']=cell.tolist()

      # Independent check of signed/scene/target factorisation; future draws cannot enter this calculation.
      for prior,tab,code,obs in ((loc.pk,loc.l[opt],zz[opt],first),(np.array(first['full']),later,z9,a['r9'])):
       pz=prior[:,None]*tab;ix=(BASEBIT==code%16//4)&(SCORE==code//16);pa=pz[:,ix].sum(1);pw=pz[:,code];assert np.allclose(pa/pa.sum(),obs['score_base']) and np.allclose(pw/pw.sum(),obs['full'])
      # At the actually encountered base endpoint, both rivals' previously sealed probabilities of the four possible new endpoint types.
      tbl=loc.l[opt].reshape(3,5,4,4);cond=tbl[:,:,b8,:].sum(1);risks[str(opt)]=(cond/cond.sum(1,keepdims=True)).tolist()
      extra=0.
      for pr,lik,obs,cd in ((loc.pk,loc.l[opt],first,zz[opt]),(np.asarray(first['full']),later,a['r9'],z9)):
       ps0=normalize(pr*lik[:,SCORE==cd//16].sum(1));extra+=float((np.asarray(obs['score_base'])-ps0)@loc.u[:,0])
      jointread[str(opt)]=dict(scene_shift=extra,value=a['value']+beta*extra,keep=int(a['value']+beta*extra>0))
     # Read-only diagnostic: counterfactual path is never supplied to the native actor.
     paths=[tracepair(rg[k,r['t8'][2][str(tar0)]][0]) for tar0 in ars]
     row['pair_after_lock']=dict(equal_terminal=(zz[0]==zz[1]),different_public_obs_on_aligned_steps=any(x[0]!=y[0] for x,y in zip(paths[0][0],paths[1][0])))
     own=route['adaptive'];which=str(own);row['pair_after_lock']['same_question_on_other_paid_route']={key:observed_feature.one(bt,sub,*paths[1-own],details[which][key]['j'])['event'] for key in ('choice','random')}
     conf=confirm_only(loc,old,mi,beta,z9);actions,baseline=decisions(loc,old,mi,beta);assert baseline[z9]==conf['keep'] and all(actions[dd0,zz[dd0],z9]==forks[str(dd0)]['full'] for dd0 in (0,1))
     img=witnesses[which]['choice']['event'];rd=advanced[which]['choice'];aa=forks[which];xctx=context(aa,rd,asks[which],img,q,r['g'],own,x6,x7,old,zz[own],z9);tk=ticket(xctx,aa['full'],rd['keep'],heads);assert tk==tks[u];pay10=0;n10=None;l10=None
     plan=before_retest(inputs(e,xctx),nn32,f32,asks[which]['choice']['j'],public_coin(i,w,k,u,4327)%24);assert plan==plans[u]
     l10,rec10=rt10[u];lm10,rr10=msgs[u];assert commit<l10<lm10<lock;zc,c10,base10=rawpay(rg,k,r,r['t10'],ps,10,commit,l10,[tar],'retest10_432');assert zc==[rec10];n10=rec10//16-2;pay10=base10+c10[0];bill['t10']+=pay10
     rb10=rg[k,r['t10'][0]][0];rv10=rg[k,r['t10'][2][str(tar)]][0];tb,ab=tracepair(rb10);tv,av=tracepair(rv10);J=np.array(plan['joint_z_h']);ix10=n10+2;prior=J[ix10]/J[ix10].sum();assert np.isclose(prior[1],plan['p1_by_z'][ix10]);aligned=next((it for it,(act0,act1) in enumerate(zip(ab,av)) if act0!=act1),None)
     assert set(rr10)==set(plan['views'])=={'choice','random','reuse'}
     for nm,vw in plan['views'].items():
      j10=vw['j'];at=None if aligned is None else aligned+1+j10//8;ch10=1+j10%8
      if at is None or at>=min(len(tb),len(tv)):direct=dict(t=at,base=None,acted=None,event=3)
      else:
       oldv,newv=tb[at][0][ch10],tv[at][0][ch10];direct=dict(t=at,base=oldv,acted=newv,event=1+int(newv>oldv)-int(newv<oldv))
      assert direct==rr10[nm];evv=direct['event'];cell=np.asarray(vw['by_z_h']);assert np.allclose((J[:,:,None]*cell).sum(0)/J.sum(0)[:,None],vw['by_h_before'])
      cc=cell[ix10];post=prior.copy() if evv==3 else prior*(cc[:,evv]/cc[:,:3].sum(1))**f32['temperature'];post/=post.sum();assert np.isclose(post[1],vw['p1'][ix10][evv],rtol=1e-10,atol=1e-12)
      vl=plan['net_only_value'][ix10]+(vw['p1'][ix10][evv]-plan['p1_by_z'][ix10])*plan['value_per_belief_unit'][ix10];assert np.isclose(vl,vw['value'][ix10][evv]) and int(vl>0)==vw['action'][ix10][evv]
      if evv==3:assert vw['p1'][ix10][evv]==plan['p1_by_z'][ix10] and vw['action'][ix10][evv]==plan['net_only_action'][ix10]
     row.update(plan432=plan,witness432=rr10,commit432=commit,retest_witness_line=lm10)
     osum=old['ordinary_sum']+forks['0']['r8']['net']+forks['0']['r9']['net'];ff=settle(tk,n10,osum,advanced[which]['random']['keep']);assert ff['ordinary']==forks['0']['ordinary'] and (not tk['request'] or len(set(tk['table']))>1)
     if not tk['request']:assert ff['now']==ff['optional']==ff['simple_yoked'] and ff['ordinary']==ff['ordinary_yoked']
     if tk['eligible']:
      assert ff['always']==tk['table'][n10+2] and ((tk['request'] and ff['always']==ff['optional']) or not tk['request'])
     else:assert ff['now']==ff['always']==ff['trusted']==ff['masked']
     row.update(ticket431=tk,final431=ff,net10=n10,cost10=pay10,seal_line=seal,retest_record_line=l10,ordinary_sum=int(osum))
     final32=act432(plan,n10,rr10,osum);assert final32['ordinary3']==int(osum+n10>0);row['final432']=final32
     got=dict(decision432=final32,decision431=ff,process430=advanced,confirmation_only=conf,policy={name:forks[str(opt)]['full'] for name,opt in route.items()},fork=forks,ordinary=forks['0']['ordinary'],fixed_masked=forks['0']['masked'],self_masked=forks[str(route['adaptive'])]['masked']);assert got==dec[u]
     row.update(process430=advanced,details430=details,route=route,opportunity=card['opportunity'],g_hat=card['calibrated_gains'][b8],g_raw=np.asarray(card['opportunity']['raw'])[b8,:,0].tolist(),old_info_prediction=card['old_info_prediction'][b8],confirmation_only=conf,gain_at_b=loc.gain[:,b8].tolist(),expected_cost=loc.cost.tolist(),prediction_diff=card['learned_target_minus_contrast'][b8],routes_by_base=card['choose']['adaptive'],observed8=zz,observed9=z9,base8=b8,cost8=[base+v for v in cost],cost9=pay9,fork=forks,expect_end_given_base=risks,utility_by_K=loc.u.tolist(),jointread=jointread,lines=[l6,a6,a7,l8,rt,eo,l9,en9,lock,end])
    else:assert dec[u]==dict(no_extra=True,full=old['keep']['full'],ordinary=old['keep']['ordinary'])
    held=[];hmode=[]
    for it,z in enumerate(r['held'],24):
     out=fresh(rg,k,r,z,ps,it,lock,'future432');a=endpoints(rg,k,z,tar,r['g']);assert int(a[0])==out[idx] and max(rg[k,sid][1] for sid in z[2].values())<end;held.append(a);bill['held']+=sum(steps(rg[k,sid][0]) for sid in (z[0],z[1],*z[2].values()))
     if tie:
      hh0=tracepair(rg[k,z[0]][0]);hh1=tracepair(rg[k,z[2][str(tar)]][0]);hmode.append(all_reads(*hh0,*hh1))
    if tie:
     arr=np.asarray(hmode);root_labels={};dist={}
     for L in (5,16):
      vals=[signature(arr[start:start+L]) for start in (0,16)];dd=[((x-ce)**2).sum(1) for x in vals];root_labels[str(L)]=[int(np.argmin(v)) for v in dd];dist[str(L)]=[v.tolist() for v in dd]
     row['held_modes432']=root_labels;row['held_dist432']=dist
     # Stored-only specificity check, disjoint future perturbations: also omit the asked channel at ALL lags and both signs.
     omit=plan['views']['choice']['j']%8;use=np.arange(48)%8!=omit
     row['held_offchannel432']=[int(np.argmin(((signature(arr[start:start+16])[use]-ce[:,use])**2).sum(1))) for start in (0,16)]
    assert len(held)==32;yr=np.asarray(held)[:,:5];row['halves']=[yr[:16].sum(0).tolist(),yr[16:].sum(0).tolist()];rows.append(row);ct.update(primary=int(sv==1),secondary=int(sv==2),paired_extra=int(tie),held=32)
   ct['screen']+=len(pp)
 assert not roots.intersection(np.load(P26/'fit'/'training_ids.npz')['ids'])
 # Independent numeric namespaces. Read actual reported prior min/max from stored ordinary task lists for V427.
 for v in read(P26/'blind1'/'audit.json')['workers']:assert max(v['range'])<min(roots)
 prev=P27/'blind1'/'capture'/str(i);pmax=max(int(z['rt']) for d in prev.glob('window_*') for z in read(d/'records.json')['rows'].values());assert pmax<min(roots)
 for prevroot in (P28,P29,P30,P31):
  for prv in read(prevroot/'blind1'/'audit.json')['workers']:assert max(prv['range'])<min(roots)
 possible=[]
 for pa in (P32/'blind1'/'capture'/str(i)).glob('*_blind/public_before.npz'):
  with np.load(pa) as spool:possible.extend([int(max(spool[key+'_ids'])) for key in 'UT'])
 assert possible and max(possible)<min(roots)
 f=o/f'verified_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8') as g:g.write(encode_json(rows))
 return dict(i=i,counts=ct,physical=ph,bill=bill,sha=sha(f),roots=sorted(roots),first_partial_source_max=max(possible),prior_same_source_max=pmax,range=[min(roots),max(roots)],precision=precision)
if __name__=='__main__':
 o=P32/'blind2';s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and s['code']==sha(P32/'trial432_delivery.py') and s['delivery']==sha(P32/'delivery432.py') and s['scalar_check']==sha(P32/'correction_check.json') and s['correction']==sha(P32/'CORRECTION.md') and s['model']==sha(P32/'fit'/'model.json') and s['plan']==sha(P32/'PROTOCOL.md') and s['old431']==sha(P31/'fit'/'model.json') and s['reader']==sha(P30/'cal'/'fit.json') and s['frozen_route']==sha(P29/'fit'/'model.json')
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(verify_source,range(8)))
 ct=Counter();ph=Counter();bill=Counter();roots=set()
 for v,b in zip(rs,e['workers']):
  assert v['i']==b['i'] and Counter(v['counts'])==Counter(b['counts']) and v['physical']==b['physical'];roots.update(v.pop('roots'));ct.update(v['counts']);ph.update(v['physical']);bill.update(v['bill'])
 assert max(v['first_partial_source_max'] for v in rs)<min(roots) and max(v['prior_same_source_max'] for v in rs)<min(roots) and sum(bill.values())==ph['steps']
 assert not roots.intersection(np.load(P29/'practice'/'rehearsal.npz')['ids'])
 assert all(not roots.intersection(v) for v in np.load(P31/'practice'/'ids.npz').values())
 for i in range(8):assert not roots.intersection(np.load(P23/'practice1'/f'data_{i}.npz')['id']) and not roots.intersection(np.load(P22/'practice1'/f'data_{i}.npz')['id'])
 dump(o/'audit.json',dict(complete=True,counts=ct,physical=ph,bill=bill,roots=len(roots),root_overlap_training_and_V426_to_V431=0,new_forecast_cpu=sum(v['new_forecast_cpu'] for v in e['workers']),head_cpu_seconds=sum(v['process_prediction_cpu'] for v in e['workers']),selection_cpu_seconds=sum(v['selection_process_seconds'] for v in e['workers']),workers=rs,auditor='audit432.py',code=sha(P32/'audit432.py'),native=sha(o/'exit.json')));print(dict(ct),flush=True)
