"""Check timing, physically realized interventions, root/action binding, evidence weights and whole-controller retention from captured runs, not by calling the simulator."""
from data396 import *
from concurrent.futures import ProcessPoolExecutor
import argparse
RO=('condition','matched','old_query','ordinary')
def ll(x):return np.log(np.maximum(x,1e-240))
def post(w,p,q):
 a=ll(w)+np.log(np.maximum(p,1e-20))+np.log(np.maximum(q,1e-20));a=np.exp(a-a.max());return a/a.sum()
def softv(p,v,a,I,J,wit,w,nom):
 view=[h for h in wit if nom[h]!=a]
 if not view:return 0.
 vv=np.einsum('nam,am->na',v,w);other=vv[view].copy();other[:,a]=-np.inf;g=v[view,a]-other.max(1)[:,None];L=p[I,a].T[:,None,:]*p[J,a].T[None,:,:]*w[a];return float(np.maximum(0,L@g.T).sum(axis=(0,1)).mean()-np.maximum(0,g@w[a]).mean())
def cmp(k,m,fall):return tuple((k,m,fall))
def calc(args):
 r,i,C,waves=args;d0=r/str(i);out=defaultdict(lambda:defaultdict(Counter));examples={};phys=Counter();seen={k:set() for k in K};ret={k:{n:'frozen' for n in RO} for k in K};runw={};mis={};G=-1;final=js(d0/'chosen_before_blind.json');cross=defaultdict(Counter);roots0={}
 def inc(sec,key,**q):out[sec][key].update(q)
 for ph,j in [('practice',j) for j in range(waves)]+[('trial',0)]+[('blind',z) for z in range(C['blind_panels'])]:
  d=d0/f'{j:03}_{ph}';pre=js(d/'before_outcomes.json');stage=pre['stage'];K0=pre['options'];S0=js(d/'ordinary.json');counts=js(d/'cost.json')['n'];phys.update(counts);Z=arr(d/'public_before.npz');trials=js(d/'factual_answers.json' if stage=='discover' else d/'completed_programs.json');dec=js(d/'paired_questions_before_tests.json' if stage=='discover' else d/'after_whole_trial.json');nativ={};ref={};opened={}
  with gzip.open(d/'acting.jsonl.gz','rt',encoding='utf8') as f:
   for line in f:
    q=json.loads(line)
    if q[0]=='send5':opened[q[1]]=q[2:];continue
    _,idx,k,h,root,ask,bit,tr,issued,executed=q;assert q[0]=='finish' and idx not in nativ and len(tr)<=14 and executed==[v[2] for v in tr[:len(issued)]] and root==Z[k+'_ids'][h];assert [v[0]+[v[1]] for v in tr[:4]]==Z[k+'_O'][h].tolist() and issued[:3]==Z[k+'_Q'][h].tolist()
    if len(tr)>5:assert opened.pop(idx)==[k,h,root,issued[4],executed[4],tr[5][0]+[tr[5][1]],ask] and issued[5]==ask
    else:assert ask==-3
    nativ[idx]=(k,h,ask,bit,tr,issued,executed)
  assert not opened
  with gzip.open(d/'reference.jsonl.gz','rt',encoding='utf8') as f:
   for line in f:
    a=json.loads(line)
    if a[0]=='finished':
     _,ix,k,h,root,tag,slot,bit,tr,su,ex=a;assert tag=='reference' and slot==0 and root==Z[k+'_ids'][h] and ex==[v[2] for v in tr[:len(su)]];ref[k,h]=(ix,bit,len(tr))
  assert len(nativ)+len(ref)==counts['episodes'] and sum(map(lambda q:len(q[4]),nativ.values()))+sum(q[2] for q in ref.values())==counts['steps'];used=set()
  def actual(k,h,v):
   ix=v['id'];used.add(ix);kc,hc,a,b,t,s,e=nativ[ix];assert (kc,hc,a,b,len(t))==(k,h,v['late'],v['bit'],v['steps']);return b,t,s,e
  g0=K0['U']['gen']['condition']
  if g0!=G:
   runw={(k,role):np.ones((4,5))/5 for role in RO for k in K};mis={n:v.copy() for n,v in runw.items()};G=g0
  for k in K:
   z=pubz(Z,k);p=arr(d/(k+'_issued.npz'));nom=p['nom'];goal=p['g'];ids=p['roots'];assert np.array_equal(ids,z['ids']) and np.array_equal(goal,z['g']) and not seen[k].intersection(ids);seen[k].update(ids);pref=K0[k]['prefix'];commands={nm:v for nm,v in p.items() if '/' in nm or nm in ('natural','original','frozen')};n=len(ids);srow=S0[k];truth={};pf={a:[] for a in RO}
   for role in RO:
    v=p[role+'_gain'];w=p[role+'_w'];wrong=p[role+'_wrong'];assert np.allclose(runw[k,role],w,atol=1e-11) and np.allclose(wrong,mis[k,role],atol=1e-11) and K0[k]['references'][role+'/retained']==ret[k][role] and (ph!='blind' or K0[k]['references'][role+'/selected']==final[k+'/'+role])
    for lbl,ww in [('candidate',w),('misbound',wrong),('no_receipt_update',np.ones((4,5))/5)]:
     vv=np.einsum('nam,am->na',v,ww);ii=np.arange(n);ac=vv.argmax(1);assert np.array_equal(np.where(nom<0,-3,np.where(vv[ii,np.maximum(nom,0)]>=vv[ii,ac],nom,ac)),commands[role+'/'+lbl])
   for h,row in enumerate(srow):
    b=row['ref'];assert ref[k,h]==(b['id'],b['bit'],b['steps']);truth[h]=b['bit'];sy={};ww={}
    for role in RO:
     t=row['experienced'][role];q,tr,su,ac=actual(k,h,t);bad=not bool(q&int(goal[h]));pf[role].append(bad);sy[role]=uof(b['bit'],q,goal[h]);assert commands[role+'/retained'][h]==t['late']
     if len(tr)>5:
      o4=tr[4][0]+[tr[4][1]];o5=tr[5][0]+[tr[5][1]];assert pref[h]['o5']==o5 and pref[h]['exec4']==ac[4] and nom[h]==o5[9] and p['u'][h]==su[4] and np.array_equal(p['o'][h],observed(o4,o5,ac[4]))
     else:assert nom[h]==-3 and pref[h]['o5'] is None
     if stage=='discover':inc('service',k+'/'+role,n=1,failed=int(bad),effect=sy[role],steps=t['steps'])
    if stage=='discover':
     for other in RO[1:]:inc('service_paired',k+'/'+other,net=sy['condition']-sy[other],help=int(sy['condition']>sy[other]),harm=int(sy['condition']<sy[other]))
   if stage=='discover':
    wt=dec['witness'][k];allks=dec['tickets'][k];assert len(set(len(q) for q in allks.values()))==1
    for role in RO:
     w=runw[k,role];wrong=mis[k,role];cp=p[role+'_prob'];vv=p[role+'_gain'];buy=[];ss=0;cost=0
     for ii,(q,t) in enumerate(zip(allks[role],trials[k+'/'+role])):
      I,J=q['h'];a=q['a'];assert I!=J and I not in wt and J not in wt and [int(ids[I]),int(ids[J])]==q['roots'] and t['h']==[I,J] and t['a']==a and not {I,J}.intersection(buy);buy.extend((I,J));assert goal[I]==goal[J]==q['goal'] and nom[I]==nom[J]==q['natural'] and a!=nom[I];assert q['source_failed']==pf[role][I] and (q['why']!='directed' or q['source_failed'])
      if role=='matched':target=allks['condition'][ii];assert [target[h] for h in ('a','natural','goal')]==[q[h] for h in ('a','natural','goal')]
      P=np.array(q['facts']);V=np.array(q['gains']);old=np.array(q['weights']);assert np.allclose(P,cp[[I,J],a],atol=1e-7) and np.allclose(V,vv[[I,J],a],atol=1e-7) and np.allclose(old,p[role+'_w'][a]);assert q['side']==list(p[role+'_side'][[I,J],a]) and q['same_side']==(q['side'][0]==q['side'][1]);ys=[];F0=[];ends=[]
      if role=='condition':
       value=softv(cp,vv,a,I,J,wt,p[role+'_w'],nom);assert abs(value-q['information'])<3e-7 and value>=-3e-7
      for b,(h,rr) in enumerate(zip((I,J),t['paths'])):
       rid,idx,idy,wire=rr;br=truth[h];assert rid==ref[k,h][0];kb,hb,ab,zb,tb,sb,eb=nativ[idx];ka,ha,aa,za,ta,sa,ea=nativ[idy];used.update((idx,idy));assert (kb,hb,ab,ka,ha,aa)==(k,h,nom[h],k,h,a) and tb[:5]==ta[:5] and tb[5][:2]==ta[5][:2] and sb[:5]==sa[:5] and br*16+zb*4+za==wire
       fs=int(DEL[wire]);assert t['observed'][b]==fs;F0.append(fs);ys.append(uof(br,za,goal[h])-uof(br,zb,goal[h]));ends.append([br,zb,za]);cost+=ref[k,h][2]+len(tb)+len(ta)
      f1,f2=F0;w0=w[a].copy();assert np.allclose(w0,t['before'],atol=1e-10);ww=post(w0,P[0,:,f1],P[1,:,f2]);assert np.allclose(ww,t['after'],atol=1e-10);w[a]=ww;wrong[a]=post(wrong[a],P[0,:,f2],P[1,:,f1]);pred=V@old;df=pred[0]-pred[1];actuald=ys[0]-ys[1];lls=ll(P[0,:,f1])+ll(P[1,:,f2]);chg=.5*np.abs(ww-w0).sum()
      k0=k+'/'+role;stats=dict(tickets=1,failed_trigger=int(q['why']=='directed'),scheduled=int(q['why']=='schedule'),two_sides=int(not q['same_side']),forecast_strict_opposites=int(pred.min()<0<pred.max()),actual_different=int(actuald!=0),one_help_one_not=int(max(ys)>0 and min(ys)<=0),true_opposites=int(max(ys)>0 and min(ys)<0),differences_ranked=int(actuald!=0 and np.sign(df)==np.sign(actuald)),effect_changed=int(ys[0]!=0)+int(ys[1]!=0),distinct_facts=int(f1!=f2),context_ll_minus_pool=float(lls[2]-lls[1]),context_ll_minus_wrong=float(lls[2]-lls[3]),prefer_actual_side=int(lls[2]-lls[3]>1e-6),contradict_actual_side=int(lls[2]-lls[3]<-1e-6),weight_move=float(chg),new_leader=int(w0.argmax()!=ww.argmax()),distance=q['distance'],outcome_equivalent=int(ys[0]==ys[1]))
      inc('practice',k0,**stats);inc('by_panel_quarter',k0+'/'+str(min(3,4*j//waves)),**stats)
      for tag,good in [('support',lls[2]-lls[3]>.3 and actuald!=0),('disconfirm',lls[2]-lls[3]<-.3 and actuald!=0),('false_flip',pred.min()<0<pred.max() and ys[0]==ys[1])]:
       ex=k0+'/'+tag
       if role=='condition' and good and ex not in examples:examples[ex]=dict(source=i,wave=j,generation=G,roots=q['roots'],same_action=a,natural=q['natural'],goal=q['goal'],conditions=q['side'],expected=pred.tolist(),real=ys,terminal=ends,F=F0,before=w0.tolist(),after=ww.tolist(),ll_ratio=float(lls[2]-lls[3]))
     assert costs_ok(cost,counts,k+'/'+role+'/trial_steps');inc('practice',k+'/'+role,steps=cost)
   else:
    sums=Counter()
    for h,row in enumerate(trials[k]):
     b=truth[h];assert row['root']==ids[h];bs={int(a):actual(k,h,rc)[0] for a,rc in row['actual'].items()};ys={a:uof(b,va,goal[h]) for a,va in bs.items()};v={nm:ys[int(aa[h])] for nm,aa in commands.items()};sums.update(v);assert row['values']==v
     if ph!='blind':continue
     assert set(bs)==(set(range(4)) if nom[h]>=0 else {-3});cap=max(ys.values());nat=v['natural'];base=v['frozen']
     for nm,y in v.items():
      inc('blind',k+'/'+nm,n=1,requests_changed=int(commands[nm][h]!=nom[h]),net_natural=y-nat,net_frozen=y-base,net_original=y-v['original'],help=int(y>nat),harm=int(y<nat),opportunities=int(cap>nat),best_at_opportunity=int(cap>nat and y==cap))
     for aa,bb in [(role+'/candidate',role+'/'+c) for role in RO for c in ('misbound','no_receipt_update')]+[('condition/'+t,o+'/'+t) for t in ('candidate','retained','selected') for o in RO[1:]]:
      dv=v[aa]-v[bb];inc('policy_comparison',k+'/'+aa+':'+bb,n=1,changed=int(commands[aa][h]!=commands[bb][h]),help=int(dv>0),harm=int(dv<0),net=dv)
      if dv!=0 and aa=='condition/candidate' and bb=='condition/misbound':
       tag=k+('/binding_help' if dv>0 else '/binding_harm')
       if tag not in examples:examples[tag]=dict(source=i,panel=j,root=int(ids[h]),goal=int(goal[h]),natural=int(nom[h]),reference=b,terminal=bs,correct_request=int(commands[aa][h]),wrong_request=int(commands[bb][h]))
     if nom[h]<0:continue
     for role in RO:
      w=p[role+'_w'];pp=p[role+'_prob'][h];v0=p[role+'_gain'][h];sco=np.einsum('amf,am->af',pp,w);dv=(v0*w).sum(1);ha=int(commands[role+'/candidate'][h]);others=[a for a in range(4) if a!=nom[h]];best=max(others,key=lambda a:dv[a]);opp=cap>nat;inc('gap',k+'/'+role,opportunity=int(opp),won=int(v[role+'/candidate']>nat),correct_alt_not_used=int(opp and v[role+'/candidate']<=nat and ys[best]>nat),wrong_top=int(opp and v[role+'/candidate']<=nat and ys[best]<=nat),harm_no_opportunity=int(not opp and v[role+'/candidate']<nat))
      for a in others:
       t=b*16+bs[nom[h]]*4+bs[a];y=ys[a]-nat;f0=DEL[t];f=sco[a];inc('forecast',k+'/'+role,cells=1,facts_nll=-float(ll(f[f0])),brier=float(((f-EYE9[f0])**2).sum()),effect_different=int(y!=0),sign_correct=int(y!=0 and np.sign(dv[a])==np.sign(y)),absolute_squared_error=float((dv[a]-y)**2))
    assert dict(sums)==dec[k]['scores']
    if ph=='blind':assert dec[k]['retention']=={}
    else:
     for role in RO:
      decn=dec[k]['retention'][role];pick=max((role+'/retained','natural','original','frozen',role+'/candidate'),key=sums.get);assert decn['option']==pick and decn['old']==ret[k][role]
      if stage=='audition':ret[k][role]=decn['id'];inc('retention',k+'/'+role,**{pick:1})
      else:assert decn['id']==final[k+'/'+role];inc('final_choice',k+'/'+role,**{pick:1})
  assert used==set(nativ)
 return dict(source=i,metrics=dict(out),physical=phys,examples=examples)
def costs_ok(a,b,k):return a==b.get(k,0)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');arg=ap.parse_args();r=HERE/('wire1' if arg.wire else 'run1');end=js(r/'exit.json');C=js(r/'start.json')['cfg'];assert end['complete'];out=r/'readout';out.mkdir();ct=Counter();total=defaultdict(lambda:defaultdict(Counter));ex={}
 with ProcessPoolExecutor(max_workers=min(5,len(C['sources']))) as pp:
  for v in pp.map(calc,[(r,i,C,end['waves']) for i in C['sources']]):
   put(out/(str(v['source'])+'.json'),v);ct.update(v['physical'])
   for t,u in v['metrics'].items():
    for n,row in u.items():total[t][n].update(row)
   for n,x in v['examples'].items():ex.setdefault(n,x)
 ec=Counter()
 for z in end['cost'].values():ec.update(z)
 assert ct==ec;put(out/'all.json',dict(metrics=dict(total),cost=ct,examples=ex))
if __name__=='__main__':main()
