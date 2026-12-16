"""Verify the one-path timing contrast from public prefixes, before-terminal choices and physically completed branches."""
from receipt_data395 import *
from receipt_net395 import Response,NAMES
from concurrent.futures import ProcessPoolExecutor
import argparse
def check(arg):
 r,i,C=arg;base=r/str(i);lib=js(LAST/'app1'/str(i)/'library.json');oldp={k:init394(i,k)['augmented'] for k in K};state={k:['original',0] for k in K};sel={};o=defaultdict(lambda:defaultdict(Counter));ex={};ct=Counter();panels=defaultdict(Counter);seen={k:set() for k in K};scores={};model={}
 def inc(ph,k,**kw):o[ph][k].update(kw)
 for ph,j in [('practice',j) for j in range(C['stages'])]+[('trial',0)]+[('blind',h) for h in range(C['blind_panels'])]:
  d=base/f'{j:03}_{ph}';Z=arr(d/'public_before.npz');cz=js(d/'complete_reaction_plans.json');stage=cz['stage'];gen=cz['generation'];receipt=js(d/'received_then_committed.json');serv=js(d/'ordinary_service.json');reals=js(d/'physical_trials.json' if stage=='discover' else d/'whole_policy_realizations.json');cs=js(d/'cost.json');ct.update(cs);phys={};rf={};s5={};used=set()
  if gen not in model:
   try:par=torch.load(base/f'learned_{gen}.pt',map_location='cpu',weights_only=False)
   except TypeError:par=torch.load(base/f'learned_{gen}.pt',map_location='cpu')
   model[gen]={k:(q['shift'],q['scale'],q['centres']) for k,q in par.items()}
  with gzip.open(d/'reference.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    q=json.loads(l)
    if q[0]=='finished':
     _,n,k,h,root,tag,slot,bit,tr,sub,did=q;assert tag=='reference' and slot==0 and root==Z[k+'_ids'][h] and did==[t[2] for t in tr[:len(sub)]];rf[k,h]=(n,bit,len(tr))
  with gzip.open(d/'actual.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    q=json.loads(l)
    if q[0]=='send5':_,n,k,h,root,u,di,ob,act=q;s5[n]=(k,h,root,u,di,ob,act);continue
    _,n,k,h,root,a,b,tr,sub,did=q;assert q[0]=='finish' and n not in phys and root==Z[k+'_ids'][h] and did==[v[2] for v in tr[:len(sub)]] and 4<=len(tr)<=14;t=k+'_';assert [v[0]+[v[1]] for v in tr[:4]]==Z[t+'O'][h].tolist() and sub[:3]==Z[t+'Q'][h].tolist();a3=int(Z[t+'ab'][h,Z[t+'p0'][h]]);assert sub[3]==(tr[3][1] if a3<0 else a3)
    if len(tr)>5:assert s5.pop(n)==(k,h,root,sub[4],did[4],tr[5][0]+[tr[5][1]],sub[5]) and a==sub[5]
    else:assert a==-3
    phys[n]=k,h,a,b,tr,sub,did
  assert not s5 and len(phys)==cs['live_sessions'] and len(rf)==cs['reference'] and sum(len(v[4]) for v in phys.values())+sum(t[2] for t in rf.values())==cs['steps']
  def actual(k,h,q):
   n=q['id'];used.add(n);kk,hh,act,b,tr,sub,did=phys[n];assert (k,h,q['late'],q['bit'],q['steps'])==(kk,hh,act,b,len(tr));return b,tr,sub,did
  for k in K:
   z=pubz(Z,k);V=View(z,lib[k],oldp[k]);pre=arr(d/(k+'_plan_before_first_action.npz'));rec=receipt[k];pc=cz['controllers'][k];cc=rec['final_commands_before_outcome'];assert pc['ret']==state[k] and (ph!='blind' or pc['selected']==sel[k]);assert not seen[k].intersection(z['ids']);seen[k].update(z['ids']);go=z['g'];truth=open0=None
   if ph in ('blind','trial'):fore=arr(d/(k+'_forecast_before_terminal.npz'))
   paid={a['h']:a for a in reals[k]} if stage=='discover' else {};ticket=js(d/'personal_trials_before_action.json')[k] if stage=='discover' else [];tk={u['h']:u for u in ticket};vx=arr(d/(k+'_personal.npz')) if paid else None
   s=Counter();count=0
   for h,v in enumerate(serv[k]):
    B0=v['prior']['bit'];assert rf[k,h]==(v['prior']['id'],B0,v['prior']['steps']);bit,tr,sub,did=actual(k,h,v['service']);assert v['failed']==(not bool(bit&int(go[h])));yold=uof(B0,bit,go[h]);root=v['root'];P=rec['prefix'][h];live=len(tr)>5;pr=max(V.options[h],key=V.val[h].get);u,rule=apply(V.program[pr],z['x'][h],int(z['base'][h]),z['legal'][h]);assert pr==pre['prior_program'][h] and u==pre['u'][h] and root==int(z['ids'][h]);assert len(tr)<=4 or u==sub[4];o4=tr[4][0]+[tr[4][1]] if len(tr)>4 else None;o5=tr[5][0]+[tr[5][1]] if live else None
    assert P['obs5']==o5 and P['executed4']==(did[4] if o4 else None);nom=o5[9] if live else -3;full=later(rule,zx(z['x'][h],o4,o5,u,did[4]),nom) if live else -3;assert (P['natural'],P['original'])==(nom,full)
    for g,by0 in rec['actual_code'].items():
     if not live:assert by0[h]==-1;continue
     mu,sd,Zc=model[int(g)][k];ci=int((((observed(o4,o5,did[4])-mu)/sd-Zc)**2).sum(1).argmin());assert ci==by0[h]
     pi=pre[g+'_pi'][h];vv=pre[g+'_process_value'][h];ad=Response.positive(vv);raw=Response.positive(pi@vv);assert np.isclose(pi.sum(),1,atol=2e-6) and pre[g+'_open'][h]==raw and np.array_equal(pre[g+'_live'][h],ad)
    ac={}
    for label,(name,g) in pc.items():
     if not live:ask=-3
     elif name=='original':ask=full
     elif name=='natural':ask=nom
     else:
      a=pre[str(g)+'_'+name][h];ac0=int(a[rec['actual_code'][str(g)][h]]) if np.ndim(a) else int(a);ask=ac0 if ac0>=0 else nom
     assert ask==cc[label][h];ac[label]=ask
    assert ac['ret']==v['service']['late']
    if stage=='discover':
     inc('service',k,n=1,late=int(live),failure=int(v['failed']),sum_value=yold)
     if h in paid:
      q=paid[h];ca=tk[h];assert q['a']==ca['late'] and live and (ca['why']!='own_failure_response' or v['failed']);bb,tb,_,_=actual(k,h,q['base']);ba,ta,_,_=actual(k,h,q['alternative']);assert q['base']['late']==nom and q['alternative']['late']==q['a'] and q['ref']['bit']==B0;row=make(z,h,u,q['a'],B0,(bb,tb),(ba,ta));index=next(j for j,u0 in enumerate(ticket) if u0['h']==h);assert all(np.array_equal(val,vx[name][index]) for name,val in zip(TN,row));inc('paid',k,n=1,from_failure=int(ca['why']=='own_failure_response'),help=int(uof(B0,ba,go[h])>uof(B0,bb,go[h])),harm=int(uof(B0,ba,go[h])<uof(B0,bb,go[h])))
     continue
    re=reals[k][h];br={int(a):actual(k,h,v) for a,v in re['branches'].items()};values={a:uof(B0,v[0],go[h]) for a,v in br.items()};ys={n:values[a] for n,a in ac.items()};assert ys==re['issued'];s.update(ys)
    if ph=='blind':
     assert set(br)==(set(range(4)) if live else {-3});delta=lambda l,r:ys[l]-ys[r];cap=max(values.values())
     for nm,y in ys.items():
      dd=delta(nm,'original');q=k+'/'+nm;inc(ph,q,n=1,late=int(live),relative_to_original=dd,help_vs_original=int(dd>0),harm_vs_original=int(dd<0),relative_to_natural=delta(nm,'natural'),different_request=int(ac[nm]!=full),beats_natural=int(y>ys['natural']),worse_than_natural=int(y<ys['natural']),available_vs_natural=int(cap>ys['natural']),best_if_different=int(cap>ys['natural'] and y==cap))
     for alt in ('open','sampled','early_direct','end_live','scalar_live','natural','original'):
      delta0=delta('live',alt);changed=ac['live']!=ac[alt];different_execution=bool(live and br[ac['live']][3][5]!=br[ac[alt]][3][5]);inc('live_minus',k+'/'+alt,n=1,changed=int(changed),different_execution=int(different_execution),help=int(delta0>0),harm=int(delta0<0),net=delta0);panels[k+'/'+alt+'/'+str(j)].update(gain=delta0)
     if not live:continue
     cg=rec['actual_code'][str(gen)][h];pi=pre[str(gen)+'_pi'][h];table=pre[str(gen)+'_live'][h];actuals=np.where(table>=0,table,nom);yp=np.array([values[a] for a in actuals]);elog=float(pi@yp);cpb=float(pi[cg]);cap0=cap-ys['natural'];dist=cap>min(values.values())
     inc('observation',k,n=1,top1=int(cg==pi.argmax()),code_nll=-float(np.log(max(cpb,1e-30))),base_nll=-float(np.log(max(fore['code_prior_freq'][cg],1e-30))),within_expected_information=float(pre[str(gen)+'_model_value_of_observing'][h]),net_vs_all_imagined=float(ys['live']-elog),opportunity=int(cap0>0),distinct_actual=int(dist),live_hits_original=int(ac['live']==full),potentially_contingent=int(len(set(actuals))>1),live_selected_nonmodal=int(ac['live']!=actuals[pi.argmax()]),different_when_unexpected=int(cg!=pi.argmax() and ac['live']!=ac['open']))
     for a,(ba,tr2,_,_) in br.items():
      T=B0*16+br[nom][0]*4+ba;A=aux(tr2,br[nom][1]);pnames=('live','open','sampled','early_direct','end_live');su={}
      for nm in pnames:
       pr=fore[nm+'_pt'][h,a];assert abs(pr.sum()-1)<3e-6;su[nm]=-float(np.log(max(pr[T],1e-30)));inc('fact_loss',k+'/'+nm,cells=1,term_nll=su[nm])
      for nm in ('live','open'):
       pr=fore[nm+'_f'][h,a];assert np.allclose(pr.sum(1),1,atol=2e-6);loss=-np.log(np.maximum(pr[np.arange(len(A)),A],1e-30));inc('fact_loss',k+'/'+nm,fact_entries=len(A),fact_nll=float(loss.sum()))
     di=delta('live','open');tag=k+('/help' if di>0 else '/harm')
     if di and tag not in ex:
      ex[tag]=dict(source=i,panel=j,root=root,goal=int(go[h]),issued4=int(u),received4=did[4],obs5=o5,forecast_receipt=pi.tolist(),mode=int(pi.argmax()),actual_code=int(cg),value_before_observation=pre[str(gen)+'_process_value'][h].T.dot(pi).tolist(),value_after_observation=pre[str(gen)+'_process_value'][h,cg].tolist(),selected={x:ac[x] for x in ('open','live','original','sampled')},bits={a:v[0] for a,v in br.items()},ref=B0)
   if stage!='discover':
    dec=js(d/'retention_after_real_trial.json');assert dict(s)==dec['sums'][k]
    if stage=='audition':
     win=s['live']>s['ret'];assert win==dec['change'][k]['yes'];inc('mid',k,changed=int(win));state[k]=['live',gen] if win else state[k]
    if ph=='trial':
     win=max(('original','ret','open','live'),key=s.get);assert win==dec['change'][k]['option'];sel[k]=pc[win];inc('adopt',k,**{win:1})
  assert used==set(phys)
 assert dict(ct)==js(base/'end.json')['cost'];return dict(source=i,metrics=dict(o),cost=ct,examples=ex,panels=panels,selected=sel)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();r=ROOT/('react_wire1' if a.wire else 'react1');assert js(r/'exit.json')['complete'];C=js(r/'start.json')['cfg'];d=r/'readout';d.mkdir();tot=defaultdict(lambda:defaultdict(Counter));ct=Counter();ex={};p=defaultdict(Counter)
 with ProcessPoolExecutor(max_workers=min(4,len(C['sources']))) as pp:
  for v in pp.map(check,[(r,i,C) for i in C['sources']]):
   put(d/(str(v['source'])+'.json'),v);ct.update(v['cost'])
   for t,g in v['metrics'].items():
    for k,x in g.items():tot[t][k].update(x)
   for k,w in v['examples'].items():ex.setdefault(k,w)
   for k,w in v['panels'].items():p[k].update(w)
 put(d/'all.json',dict(metrics=dict(tot),cost=ct,examples=ex,panels=p))
if __name__=='__main__':main()

