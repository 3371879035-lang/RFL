from measure397 import ROOT,K,Counter,defaultdict,ProcessPoolExecutor,np,js,put,zarr,u
from pathlib import Path
import gzip,json,argparse
S=('ground','public','swapped','random')
def plan(e,s):return f'{e}:{s}'
def sep(n):return tuple(map(int,n.split(':')))
def phys(d):
 m={};tim={};obs={};step=0;native={};rp={};sent={}
 with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
  for l in f:
   r=json.loads(l);t=r[0]
   if t=='second_questions_issued':assert step==0;step=1;continue
   if t=='witness_nominations_issued':assert step==1;step=2;continue
   if t=='receipt':_,k,h,e,o=r;m[k,h,e]=o;tim[k,h,e]=step;continue
   if t=='send5':_,pid,k,h,rt,e,ex,o5,a=r;sent[k,pid]=(h,rt,e,ex,o5,a);continue
   _,idx,k,h,rt,a,b,tr,su,ex=r;assert t=='finish' and (k,idx) not in native and ex==[z[2] for z in tr[:len(su)]]
   if len(tr)>5:assert sent.pop((k,idx))==(h,rt,su[4],ex[4],tr[5][0]+[tr[5][1]],a) and su[5]==a
   native[k,idx]=dict(h=h,r=rt,a=a,y=b,p=su,steps=len(tr),stage=step,tr=tr[:6])
 assert not sent
 with gzip.open(d/'reference.jsonl.gz','rt',encoding='utf8') as f:
  for l in f:
   r=json.loads(l)
   if r[0]=='finished':
    _,idx,k,h,rt,t,slot,b,tr,su,ex=r;assert t=='reference' and slot==0 and ex==[z[2] for z in tr[:len(su)]];rp[k,idx]=h,rt,b,len(tr)
 return m,tim,native,rp
def one(arg):
 root,i,C=arg;d0=root/str(i);rg=defaultdict(lambda:defaultdict(Counter));examples={};cost=Counter();choice=js(d0/'choice_before_blind.json');coef={k:{s:np.zeros(10) for s in S} for k in K};xy={k:{s:([],[]) for s in S} for k in K};ca={k:([],[]) for k in K};CS=js(d0/'earned_from_complete_programs.json');seen={k:set() for k in K}
 def inc(g,key,**x):rg[g][key].update(x)
 for nm,ph,j in [('investigate','practice',j) for j in range(C['windows'])]+[('calibrate','practice',C['windows']+j) for j in range(C['cal_windows'])]+[('trial','trial',0)]+[('blind','blind',h) for h in range(C['blind_panels'])]:
  d=d0/f'{j:03}_{ph}';co0=js(d/'cost.json');assert co0['stage']==nm;co=co0['counts'];cost.update(co);me,at,raw,ref=phys(d);assert len(raw)+len(ref)==co['episodes'] and len(raw)==co['actual'] and sum(r['steps'] for r in raw.values())+sum(r[3] for r in ref.values())==co['steps'];used=set();urs=set()
  if nm=='investigate':
   ids=js(d/'public_candidate_sets.json');ord=js(d/'ordinary_sources.json');tickets=js(d/'first_experiments_and_common_witness_before_forks.json');first=js(d/'physically_observed_first_facts.json');ask=js(d/'new_questions_before_untried_action.json');actual=js(d/'untried_source_results.json');noms=js(d/'all_nominations_before_witness_action.json');out=js(d/'witness_outcomes_and_learning.json')
  else:whole=js(d/'whole_programs.json')
  for k in K:
   q=zarr(d/(k+'_before.npz'));z=q['root'];b=q['b'];g=q['g'];assert not seen[k].intersection(z);seen[k].update(z);N=len(z)
   def ref0(h,rr):
    idx=rr['id'];v=ref[k,idx];urs.add((k,idx));assert v[:3]==(h,z[h],rr['bit']) and v[3]==rr['steps'];return v[2]
   def read(h,name,ob,stage=None):
    e,a=sep(name);v=raw[k,ob['id']];used.add((k,ob['id']));p=me[k,h,e];r0=(-3 if p['nat']<0 else a if a<4 else p[{4:'resp',5:'nat',6:'old'}[a]]);assert p['root']==z[h] and (v['h'],v['r'],v['y'],v['a'],v['steps'])==(h,z[h],ob['bit'],r0,ob['steps']) and (len(v['p'])<=4 or v['p'][4]==e)
    if v['steps']>5:assert p['o5']==v['tr'][5][0]+[v['tr'][5][1]] and p['o4']==v['tr'][4][0]+[v['tr'][4][1]] and p['did']==v['tr'][4][2]
    if stage is not None:assert v['stage']==stage
    return v['y']
   if nm=='investigate':
    so=ids[k];aa=set(so['anchors']);ww=set(so['pool']);assert not aa&ww;known={}
    for r in ord[k]:
     h=r['h'];assert h in aa;known[h]=read(h,plan(b[h],5),r['value'],0)
    assert set(known)==aa and len(tickets[k])==len(so['tickets'])
    st={s:[0,0,0] for s in S}
    for t,dis,fr,opts,ac,nom,outc in zip(tickets[k],so['tickets'],first[k],ask[k],actual[k],noms[k],out['events'][k]):
     h,e,w,b0=t['h'],t['v'],t['w'],t['b'];assert h in aa and w in ww and b0==b[w]==b[h] and e!=b0 and g[w]==g[h] and any(h==a and e==v and w in v0 for a,v,v0 in dis['opts']);assert known[h]==t['ordinary'] and (t['why']!='failure' or not known[h]&g[h]);assert t['root']==z[h] and t['prospective_root']==z[w]
     B=ref0(h,fr['B']);Bw=ref0(w,outc['B']);f0={n:read(h,n,a,0) for n,a in fr['first'].items()};assert set(f0)=={plan(v,s) for v in (b0,e) for s in (5,4)}
     for v in (b0,e):assert at[k,h,v]==0 and at[k,w,v]==2
     g0=int(g[h]);bn=u(B,f0[plan(b0,5)],g0);wd={n:read(w,n,o,2) for n,o in outc['actual'].items()};wN=plan(b0,5);BW=u(Bw,wd[wN],g0);wdy={n:u(Bw,v,g0)-BW for n,v in wd.items()};assert wdy==outc['factual']
     cand=opts['menu'];qa=opts['proposed'];assert set(cand)=={plan(v,a) for v in (b0,e) if me[k,h,v]['nat']>=0 for a in range(4) if a not in (me[k,h,v]['resp'],me[k,h,v]['nat'])}
     for tag,saved in cand.items():
      es,a=sep(tag);o=opts['before'][str(es)];other=e if es==b0 else b0;cond=np.array(o['conditional'])[a];p=np.array(o['p']);br=np.array(o['br']);cown=f0[plan(es,5)];cother=f0[plan(other,5)];assert np.allclose(br.sum(1),1) and np.isclose(p.sum(),1) and abs(p@(br*cond).sum(1)-saved['public'])<2e-6 and np.isclose(cond[cown,B],saved['ground']) and np.isclose(cond[cother,B],saved['swapped'])
     if not cand:assert not qa;continue
     assert set(qa)==set(S)
     for s in S[:-1]:assert qa[s]==max(cand,key=lambda tag:cand[tag][s])
     if f0[plan(b0,5)]==f0[plan(e,5)]:assert qa['ground']==qa['swapped']
     begin={n:u(B,c,g0)-bn for n,c in f0.items()};best=max(begin.values());bw=max(wdy[n] for n in f0);ts={};tw={};vn={};bb0=int(b0)
     for s,n in qa.items():
      ended=read(h,n,ac[s],1);src=u(B,ended,g0)-bn;true_w=wdy[n];tem={**begin,n:src};v=nom[s];assert set(tem)==set(v['est']);own=v['est'];realbest=max(tem,key=tem.get)
      for pp,r in own.items():
       z0,j0=sep(pp);pS=q['pre'][h,z0,j0]-q['pre'][h,b0,5];pW=q['pre'][w,z0,j0]-q['pre'][w,b0,5];assert abs(r['source_pred']-pS)<2e-6 and abs(r['w0']-pW)<2e-6 and r['source_fact']==tem[pp] and abs(r['resid']-(tem[pp]-pS))<2e-6;f=np.array(r['x']);assert abs(r['rate']-np.clip(f@coef[k][s],-1,1))<1e-6 and abs(r['updated']-r['w0']-r['rate']*r['resid'])<1e-6
       if pp!=wN:xy[k][s][0].append(f*r['resid']);xy[k][s][1].append(wdy[pp]-r['w0'])
      assert realbest==v['repeat'] and v['no_source']==max(own,key=lambda l:own[l]['w0']) and v['learned']==max(own,key=lambda l:own[l]['updated']);ts[s]=src;tw[s]=true_w;vn[s]=wdy[v['learned']];non=qa['public']!=n;st[s][0]+=1;st[s][1]+=ac[s]['steps'];st[s][2]+=outc['actual'][n]['steps']
      inc('query',k+'/'+s,n=1,failed_trigger=int(t['why']=='failure'),distinct_request=int(non),source_net=src,witness_net=true_w,source_above_first=int(src>best),source_added_value=max(0,src-best),witness_above_first=int(true_w>bw),witness_added_value=max(0,true_w-bw),source_novel_terminal=int(ended not in set(f0.values())),witness_novel_terminal=int(wd[n] not in {wd[tag] for tag in f0}),source_good_witness_not=int(src>0 and true_w<=0),learned=vn[s],no_source=wdy[v['no_source']],copy_source=wdy[v['repeat']],learned_differs=int(v['learned']!=v['no_source']),witness_seen_branch_changed=int(me[k,h,sep(n)[0]]['nat']!=me[k,w,sep(n)[0]]['nat']))
     for s in S[1:]:
      qs=qa['ground'];x=ts['ground']-ts[s];y=tw['ground']-tw[s];nn=vn['ground']-vn[s];inc('paired',k+'/'+s,n=1,which_changed=int(qs!=qa[s]),source_help=int(x>0),source_harm=int(x<0),source_net=x,witness_help=int(y>0),witness_harm=int(y<0),witness_net=y,nominated_help=int(nn>0),nominated_harm=int(nn<0),nominated_net=nn)
      for nm1,ok in [('found_but_failed_transfer',x>0 and y<0),('useful_in_both',x>0 and y>0),('rescued',nn>0 and y<=0)]:
       tag=k+'/'+s+'/'+nm1
       if ok and tag not in examples:examples[tag]=dict(source=i,wave=j,source_root=t['root'],witness_root=t['prospective_root'],initial=begin,ground=qs,other=qa[s],new_source=[ts['ground'],ts[s]],new_witness=[tw['ground'],tw[s]],nominated=[nom['ground']['learned'],nom[s]['learned']],nominated_effect=[vn['ground'],vn[s]])
    for s in S:
     assert st[s]==[co.get(k+'/'+s+'/'+c,0) for c in ('duels','added_source_steps','added_witness_steps')];X,Y=map(np.asarray,xy[k][s])
     if len(Y):coef[k][s]=np.linalg.solve(X.T@X+5*np.eye(10),X.T@Y)
     assert np.allclose(coef[k][s],out['transport'][k][s])
   else:
    early=js(d/(k+'_early_issued.json'));late=js(d/(k+'_after_receipt_before_terminal.json'));acts=late['commands'];tabs=late['tables'];ck=whole[k];rows=ck['actual'];sums=Counter()
    if nm=='blind':early['selected']=early[choice[k]]
    for h,r in enumerate(rows):
     assert r['root']==z[h];B=ref0(h,r['B']);bits={n:read(h,n,t) for n,t in r['branches'].items()};Y={n:u(B,val,int(g[h])) for n,val in bits.items()};vals={s:Y[plan(e[h],acts[s][h])] for s,e in early.items()};assert vals==r['values'];sums.update(vals)
     if nm=='calibrate':
      v=early['alternative'][h];b0=b[h]
      if v!=b0:
       q0=q['pre'][h];f=np.r_[1,q0[v,5]-q0[b0,5],max(q0[v,:4].max(),q0[v,5])-max(q0[b0,:4].max(),q0[b0,5]),q['p0'][h,v]-q['p0'][h,b0],np.eye(4)[v]];delta=vals['alternative']-vals['own'];ca[k][0].append(f);ca[k][1].append(delta);inc('early_learning',k,n=1,total=delta,better=int(delta>0),worse=int(delta<0),naturals=Y[plan(v,5)]-Y[plan(b0,5)])
     else:
      b0=b[h]
      for s,es in early.items():
       a=acts[s][h];v=es[h];post=tabs[plan(h,v)]['post'];z1=q['pre'][h,v]
       if s in ('respond','empirical','achieved','unverified_max'):assert a==max([5,0,1,2,3],key=lambda j:post[j])
       if s=='precommit':assert a==max([5,0,1,2,3],key=lambda j:z1[j]) or abs(z1[a]-max(z1[j] for j in [5,0,1,2,3]))<1e-6
      if nm!='blind':continue
      natural=vals['natural'];live=vals['respond'];prev=vals['prior_r'];allv=max(Y.values());fixedmax=max(Y[plan(b0,a)] for a in range(6));tiny=max(natural,prev);immovable=int('0'=='1');avail=fixedmax>natural;early_only_best=max(Y[n] for n in Y if sep(n)[1]==5)
      inc('reachable',k,n=1,late_lit_can_help=int(avail),old_menu_can_help=int(tiny>natural),only_outside_old=int(fixedmax>tiny),practical_response_found=int(avail and live==fixedmax),all_can_help=int(allv>natural),early_only=int(early_only_best>natural))
      for s,y in vals.items():
       dv=y-natural;early_v=early[s][h];default_delta=Y[plan(early_v,5)]-Y[plan(b0,5)];d=y-live;md=me[k,h,early_v];ex=md['nat'] if acts[s][h]==5 else md['resp'] if acts[s][h]==4 else md['old'] if acts[s][h]==6 else acts[s][h];sol=int(bool(bits[plan(b0,5)]&int(g[h])));inc('blind',k+'/'+s,n=1,rel_natural=dv,rel_response=d,rel_frozen_response=y-vals['warm_respond'],rel_old_constant=y-vals['old_constant'],help=int(dv>0),harm=int(dv<0),early_changed=int(early_v!=b0),real_late_change=int(ex!=md['nat'] and md['nat']>=0),net_early_component=default_delta,future_extra=dv-default_delta,missed=int(allv>natural and dv<=0),when_no_opportunity_hurt=int(allv==natural and dv<0));inc('by_default',k+'/'+s+('/met' if sol else '/miss'),n=1,net=dv,help=int(dv>0),harm=int(dv<0))
      for alt in ['precommit','warm_respond','prior_r','natural','achieved','empirical','unverified_max']:
       v=live-vals[alt];inc('response_comparison',k+'/'+alt,n=1,requests_changed=int(early['respond'][h]!=early[alt][h] or acts['respond'][h]!=acts[alt][h]),help=int(v>0),harm=int(v<0),net=v)
       if alt=='precommit' and v:
        tag=k+('/receipt_help' if v>0 else '/receipt_harm')
        if tag not in examples:examples[tag]=dict(source=i,panel=j,root=int(z[h]),natural=int(b0),receipt=me[k,h,b0],before=acts[alt][h],after=acts['respond'][h],effects={n:y-natural for n,y in Y.items() if sep(n)[0]==b0},net=v)
    assert dict(sums)==ck['scores']
    if nm=='trial':
     menu=('natural','legacy','prior_r','old_constant','scope16','precommit','warm_respond','respond','empirical','achieved','unverified_max');best=max(menu,key=sums.get);assert best==ck['selected']==choice[k];inc('adoption',k,**{best:1})
  assert used==set(raw) and urs==set(ref)
 for k in K:
  x,y=map(np.asarray,ca[k]);full=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y);glob=np.linalg.solve(x[:,:1].T@x[:,:1]+np.eye(1),x[:,:1].T@y);assert np.allclose(full,CS[k]['earned']) and np.allclose(glob,CS[k]['glob'])
 assert dict(cost)==js(d0/'end.json')['cost'];return dict(metrics=dict(rg),cost=cost,examples=examples)
def main():
 p=argparse.ArgumentParser();p.add_argument('--wire',action='store_true');w=p.parse_args().wire;root=ROOT/('second_wire2' if w else 'second2');assert js(root/'exit.json')['complete'];C=js(root/'start.json')['cfg'];dest=root/'readout';dest.mkdir();rg=defaultdict(lambda:defaultdict(Counter));cc=Counter();ex={}
 with ProcessPoolExecutor(max_workers=min(5,len(C['sources']))) as pool:
  for i,r in zip(C['sources'],pool.map(one,[(root,i,C) for i in C['sources']])):
   put(dest/(str(i)+'.json'),r);cc.update(r['cost'])
   for a,v in r['metrics'].items():
    for k,t in v.items():rg[a][k].update(t)
   for n,x in r['examples'].items():ex.setdefault(n,x)
 put(dest/'all.json',dict(metrics=dict(rg),cost=cc,examples=ex))
if __name__=='__main__':main()
