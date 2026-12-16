"""Stored native traces, factual ordering and pre/post intervention predictions. No simulator rollouts."""
from fork_model396v2 import *
from concurrent.futures import ProcessPoolExecutor
import argparse
RO=('directed','ordinary')
def logv(x):return np.log(np.maximum(x,1e-30))
def one(arg):
 r,i,C=arg;d0=r/str(i);mod={k:Think(i,k,C) for k in K};st={(k,role):Binder(mod[k]) for k in K for role in RO};ret={(k,role):'frozen' for role in RO for k in K};book={};end=js(d0/'frozen_choices.json');rg=defaultdict(lambda:defaultdict(Counter));examples={};costs=Counter();old_prior={k:init394(i,k)['augmented'] for k in K};L=js(LAST/'app1'/str(i)/'library.json');seen={k:set() for k in K}
 def inc(sec,key,**v):rg[sec][key].update(v)
 for ph,j in [('practice',j) for j in range(C['stages'])]+[('trial',0)]+[('blind',h) for h in range(C['blind_panels'])]:
  d=d0/f'{j:03}_{ph}';ini=js(d/'issued_early.json');stage=ini['stage'];Z=arr(d/'public_before.npz');lat=js(d/'late_before_service.json');S=js(d/'service.json');cost=js(d/'cost.json');costs.update(cost);raw={};ref={};opened={};used=set()
  with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    a=json.loads(l)
    if a[0]=='send5':opened[a[1]]=a[2:];continue
    _,pid,k,h,root,g5,b,tr,su,ex=a;assert a[0]=='finish' and pid not in raw and root==Z[k+'_ids'][h] and ex==[a[2] for a in tr[:len(su)]] and su[:3]==Z[k+'_Q'][h].tolist() and [a[0]+[a[1]] for a in tr[:4]]==Z[k+'_O'][h].tolist()
    if len(tr)>5:assert opened.pop(pid)==[k,h,root,su[4],ex[4],tr[5][0]+[tr[5][1]],g5] and su[5]==g5
    else:assert g5==-3
    raw[pid]=(k,h,g5,b,tr,su,ex)
  with gzip.open(d/'references.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    a=json.loads(l)
    if a[0]=='finished':
     _,pid,k,h,root,tag,slot,b,tr,su,ex=a;assert tag=='reference' and slot==0 and root==Z[k+'_ids'][h] and ex==[v[2] for v in tr[:len(su)]];ref[k,h]=(pid,b,len(tr))
  assert not opened and len(raw)==cost['live_paths'] and len(ref)==cost['reference'] and len(raw)+len(ref)==cost['episodes'] and sum(len(v[4]) for v in raw.values())+sum(v[2] for v in ref.values())==cost['steps']
  def lookup(k,h,u,a,v):
   ky=v['id'];used.add(ky);kk,hh,aa,b,tr,su,ex=raw[ky];assert (kk,hh,aa,b,len(tr))==(k,h,a,v['bit'],v['steps']) and (len(tr)<=4 or su[4]==u);return b,tr,su,ex
  if stage=='discover':ask=js(d/'questions_before_fork.json');pst=js(d/'before_four_outcomes.json');answer=js(d/'experienced_quartets.json')
  else:actual=js(d/'real_programs.json');acpt=js(d/'tested_before_adopt.json')
  for k in K:
   pre=ini['plans'][k];z=pubz(Z,k);qs=lat[k]['asked'];q0={a:np.array(b) for a,b in pre['early'].items()};th=mod[k];ac=q0['natural'];assert np.array_equal(ac,q0['original']) and np.array_equal(q0['frozen'],ac) and not set(z['ids']).intersection(seen[k]);seen[k].update(z['ids']);prior=View(z,L[k],old_prior[k]);rr=[apply(prior.program[max(q,key=v.get)],z['x'][h],int(z['base'][h]),z['legal'][h]) for h,(q,v) in enumerate(zip(prior.options,prior.val))];assert np.array_equal(ac,[x[0] for x in rr]);H=th.forecast(z,ac);saved=arr(d/(k+'_before_upstream.npz'))
   for n,f in [('p','pi'),('base','expected_base'),('d','d'),('f','F'),('side','side')]:assert np.allclose(H[n],saved[f],atol=2e-6)
   fm=phi(z,H);maps={};mode={};info={ (x['h'],x['u']):x for x in lat[k]['prefix']};cols={}
   for role in RO:
    o=st[k,role];w0=pre['fit'][role];assert np.allclose(w0['w'],o.w) and np.allclose(w0['wrong'],o.reverse) and w0['experiences']==len(o.Y) and ((w0['co'] is None and o.co is None) or np.allclose(w0['co'],o.co));assert pre['ret'][role]==ret[k,role];assert ph!='blind' or pre['selected'][role]==end[k+'/'+role]
    for nm in q0:
     if not nm.startswith(role+'/'):continue
     label=nm.split('/')[1];identity=ret[k,role] if label=='retained' else end[k+'/'+role] if label=='selected' else None
     if identity in ('natural','original','frozen'):mode[nm]=identity;assert np.array_equal(q0[nm],ac);continue
     obj,name=book[identity] if identity is not None else (o,label);early,ww=obj.choices(z,ac,H,fm,name);assert np.array_equal(early,q0[nm]);mode[nm]=name;maps[nm]=ww
   mode.update({v:v for v in ('original','natural','frozen')})
   def actualQ(info):
    rows={};ls=[];keys=[]
    for (h,u),t in info.items():
     if t['o5'] is None:assert t['nat']==-3;continue
     o=t['o5'];assert o[9]==t['nat'];row=(data4(z['x'][h],u),observed(t['o4'],o,t['exec4']),int(z['g'][h]),o[9]);ls.append(row);keys.append((h,u))
    if ls:
     f=th.actual(ls);rows={s:{m:v[j] for m,v in f.items()} for j,s in enumerate(keys)}
    return rows
   Y=actualQ(info)
   def late(h,u,m,w=None):
    ob=info[h,u];n=ob['nat']
    if n<0:return -3
    if m=='natural':return n
    if m=='original':return later(rr[h][1],zx(z['x'][h],ob['o4'],ob['o5'],u,ob['exec4']),n)
    if m=='frozen':v=Y[h,u]['prior'];return int(v.argmax()) if v.max()>0 else n
    v=(Y[h,u]['v']*w).sum(1);return int(v.argmax()) if v.max()>v[n] else n
   for nm,early in q0.items():
    assert qs[nm]==[late(h,int(u),mode[nm],maps.get(nm)) for h,u in enumerate(early)]
   fails={role:[] for role in RO}
   for h,s in enumerate(S[k]):
    assert s['root']==z['ids'][h] and ref[k,h]==(s['ref']['id'],s['ref']['bit'],s['ref']['steps']);b=ref[k,h][1];g=z['g'][h];nat,*_=lookup(k,h,ac[h],qs['natural'][h],s['natural'])
    for role in RO:
     nm=role+'/retained';bit,*_=lookup(k,h,q0[nm][h],qs[nm][h],s['actual'][role]);fails[role].append(not bool(bit&g))
     if stage=='discover':inc('service',k+'/'+role,n=1,net_natural=uof(b,bit,g)-uof(b,nat,g),fail=int(fails[role][-1]),steps=s['actual'][role]['steps'])
   if stage=='discover':
    for role in RO:
     obj=st[k,role];usedroot=set();tests=ask[k][role];obsall={ (pp['h'],u):ob for pp in pst[k][role] for u,ob in zip(pp['u'],pp['public'])};trueq=actualQ(obsall);logical=0
     for q,p,t in zip(tests,pst[k][role],answer[k][role]):
      h,a,u,v=q['h'],q['a'],*q['u'];assert h not in usedroot and u!=v and z['reach'][h] and z['legal'][h,u] and z['legal'][h,v] and u==q0[role+'/retained'][h] and (q['why']!='failure_inquiry' or fails[role][h]) and [q['h'],q['u'],a]==[p['h'],p['u'],p['a']];usedroot.add(h);idx=[u,v];ww0=np.array(q['w']);assert np.allclose(q['imagined'],H['f'][h,idx,a]) and np.allclose(q['anticipated_adv'],H['d'][h,idx,a]) and np.allclose(q['pre_baseline'],H['base'][h,idx]) and np.allclose(q['imagined_highside'],H['side'][h,idx,a])
      # This is the batch's actually issued prior, not the posterior after other answers in this same batch.
      assert np.allclose(ww0,pre['fit'][role]['w'][a]);F=[];delta=[];bs=[];g=int(z['g'][h]);bb=t['b'];assert bb==ref[k,h][1];trs=[];logical+=ref[k,h][2]
      for l,ui in enumerate(idx):
       ob=p['public'][l];n=ob['nat'];orig,old,so,eo=lookup(k,h,ui,n,t['branches'][l][0]);alt,new,sn,en=lookup(k,h,ui,a if n>=0 else -3,t['branches'][l][1]);logical+=len(old)+len(new);assert old[:5]==new[:5] and old[5:6][:1]==new[5:6][:1] if n<0 else (old[:5]==new[:5] and old[5][:2]==new[5][:2])
       if n>=0:assert ob['o5']==old[5][0]+[old[5][1]] and ob['exec4']==eo[4] and ob['o4']==old[4][0]+[old[4][1]]
       zq=trueq.get((h,ui));prob=zq['p'][a] if zq is not None else np.broadcast_to(EYE9[4],(5,9));gain=zq['v'][a] if zq is not None else np.zeros(5);assert np.allclose(prob,p['p'][l],atol=2e-6) and np.allclose(gain,p['v'][l],atol=2e-6)
       f0=int(DEL[bb*16+orig*4+alt]);F.append(f0);bs.append(uof(bb,orig,g));delta.append(uof(bb,alt,g)-bs[-1]);trs.append(old)
      assert trs[0][:4]==trs[1][:4] and trs[0][4][:2]==trs[1][4][:2];kap=bs[1]-bs[0];inter=delta[1]-delta[0];total=kap+inter;assert (F,delta,kap,inter,total)==(t['F'],t['gains'],t['kappa'],t['interaction'],t['whole'])
      P=np.array(p['p']);imag=np.array(q['imagined']);obs1=orientation(P,*F);im=orientation(imag,*F);w0=obj.w[a].copy();w1=weights_after(w0,obs1);assert np.allclose(obs1,t['likelihood'],atol=2e-8) and np.allclose(w0,t['before']) and np.allclose(w1,t['after']);obj.w[a]=w1;obj.reverse[a]=weights_after(obj.reverse[a],orientation(P,F[1],F[0]));obj.X.append(fm[h,v]-fm[h,u]);obj.Y.append(kap-H['base'][h,v]+H['base'][h,u])
      pi=np.array(q['anticipated_adv'])@ww0;pv=np.array(p['v'])@ww0;ob0,ob1=p['public'];each=ob0['nat']>=0 and ob1['nat']>=0;different=F[0]!=F[1];sign=np.sign(inter);l0=0 if not different else -float(logv(im@ww0));l1=0 if not different else -float(logv(obs1@ww0));lf0=0.;lf1=0.
      for ix,f in enumerate(F):lf0-=float(logv(imag[ix,:,f]@ww0));lf1-=float(logv(P[ix,:,f]@ww0))
      signedp=pi[1]-pi[0];signedo=pv[1]-pv[0];n=k+'/'+role;inc('quartets',n,n=1,own_failure=int(q['why']=='failure_inquiry'),both_live=int(each),different_execution=int(ob0['exec4']!=ob1['exec4']),different_natural=int(ob0['nat']!=ob1['nat']),different_facts=int(different),unequal_late_effect=int(inter!=0),early_effect=int(kap!=0),nonzero_total=int(total!=0),late_effect_reverses_sign=int(min(delta)<0<max(delta)),one_help_one_not=int(max(delta)>0 and min(delta)<=0),misleading_if_omit_cost=int(np.sign(inter)!=np.sign(total)),apparent_improvement_lost=int(inter>0 and total<=0),hidden_improvement=int(inter<=0 and total>0),pre_rank=int(sign!=0 and np.sign(signedp)==sign),receipt_rank=int(sign!=0 and np.sign(signedo)==sign),pre_nll_assignment=l0,real_nll_assignment=l1,pre_factual_nll=lf0,real_factual_nll=lf1,model_information=float(q['conditional_information']),weight_change=float(.5*np.abs(w1-w0).sum()),same_side_knowable=int(all(v is not None for v in p['which_side'])),separated_by_model=int(all(v is not None for v in p['which_side']) and p['which_side'][0]!=p['which_side'][1]));inc('quartets',n,**{'winner_'+str(w1.argmax()):1})
      for tag,cond in [('hidden_early_cost',inter>0 and total<=0),('counterexample',inter and np.sign(signedp)!=sign and np.sign(signedo)==sign),('true_flip',min(delta)<0<max(delta))]:
       key=n+'/'+tag
       if role=='directed' and cond and key not in examples:examples[key]=dict(source=i,wave=j,root=q['root'],goal=g,earlier=idx,late=a,actual_executions=[a0['exec4'] for a0 in p['public']],natural=[a0['nat'] for a0 in p['public']],prior_fact=bb,observed_terminal=[[v['bit'] for v in s] for s in t['branches']],imagined=pi.tolist(),after_receipt=pv.tolist(),real_late_gains=delta,kappa=kap,interaction=inter,total=total,weights_before=w0.tolist(),weights_after=w1.tolist())
     assert logical==cost.get(k+'/'+role+'/probe_steps',0) and len(usedroot)==len(ask[k][RO[0]]);obj.consolidate()
   else:
    sums=Counter()
    # Alternate outcome bindings inspected only after all effects were issued and physically run. Correct labelling for neutral-binding-only ablation, with exactly the same learned early-cost fit.
    frozenextra={}
    if ph=='blind':
     for role in RO:
      o=clone(st[k,role]);o.w=o.init.copy();ea,ww=o.choices(z,ac,H,fm,'full');frozenextra[role]=[(int(u),late(h,u,'full',ww)) for h,u in enumerate(ea)]
    for h,x in enumerate(actual[k]):
     g=int(z['g'][h]);bb=ref[k,h][1];values={};bits={}
     for label,s in x['branches'].items():
      u,a=map(int,label.split('/'));bit,*_=lookup(k,h,u,a,s);values[u,a]=uof(bb,bit,g);bits[u,a]=bit
     y={nm:values[int(early[h]),qs[nm][h]] for nm,early in q0.items()};assert x['values']==y and x['root']==int(z['ids'][h]);sums.update(y)
     if ph!='blind':continue
     for u in ([int(v) for v in np.flatnonzero(z['legal'][h])] if z['reach'][h] else [int(ac[h])]):
      assert all((u,a) in values for a in (range(4) if info[h,u]['nat']>=0 else [-3]))
     for nm,score in y.items():
      dd=score-y['natural'];inc('blind',k+'/'+nm,n=1,early_changed=int(q0[nm][h]!=ac[h]),relative_natural=dd,relative_frozen=score-y['frozen'],help=int(dd>0),harm=int(dd<0),possible=int(max(values.values())>y['natural']),found_best=int(max(values.values())>y['natural'] and score==max(values.values())))
     for role in RO:
      left=role+'/full';l=y[left];ul=int(q0[left][h]);fx=int(ac[h]);late_diff=l-values[ul,info[h,ul]['nat']]-(y[role+'/fixed_early']-values[fx,info[h,fx]['nat']]);kap=values[ul,info[h,ul]['nat']]-values[fx,info[h,fx]['nat']];assert kap+late_diff==l-y[role+'/fixed_early'];inc('upstream_decomposition',k+'/'+role,n=1,changed=int(ul!=fx),natural_change=kap,late_extra=late_diff,total=kap+late_diff)
      for lab in ('wrong','fixed_early','no_new','unlearned_cost','ignore_early_cost','same_cost_neutral_binding'):
       nm=role+'/'+lab;ur,ar=frozenextra[role][h] if lab=='same_cost_neutral_binding' else (int(q0[nm][h]),qs[nm][h]);r0=values[ur,ar];dlt=l-r0
       inc('pair',k+'/'+role+':'+lab,n=1,early_changed=int(ur!=ul),whole_changed=int((ur,ar)!=(ul,qs[left][h])),help=int(dlt>0),harm=int(dlt<0),net=dlt)
     for typ in ('full','selected','retained'):
      dd=y['directed/'+typ]-y['ordinary/'+typ];inc('sampling',k+'/'+typ,n=1,help=int(dd>0),harm=int(dd<0),net=dd)
    assert dict(sums)==acpt[k]['scores']
    if ph=='blind':assert acpt[k]['retain']=={}
    else:
     for role in RO:
      t=acpt[k]['retain'][role];best=max((role+'/retained','natural','original','frozen',role+'/fixed_early',role+'/full'),key=sums.get);assert best==t['best'] and ret[k,role]==t['old']
      if best in (role+'/fixed_early',role+'/full'):book[t['id']]=(clone(st[k,role]),best.split('/')[1])
      if ph=='trial':assert t['id']==end[k+'/'+role]
      else:ret[k,role]=t['id']
      inc(stage,k+'/'+role,**{best:1})
  assert used==set(raw)
 assert dict(costs)==js(d0/'end.json')['cost'];return dict(source=i,metrics=dict(rg),cost=costs,examples=examples)
def main():
 from argparse import ArgumentParser
 ap=ArgumentParser();ap.add_argument('--wire',action='store_true');x=ap.parse_args().wire;r=HERE/('fork_wire2' if x else 'fork2');assert js(r/'exit.json')['complete'];C=js(r/'start.json')['cfg'];dst=r/'readout_v2';dst.mkdir();rg=defaultdict(lambda:defaultdict(Counter));ct=Counter();examples={}
 with ProcessPoolExecutor(max_workers=min(4,len(C['sources']))) as pp:
  for z in pp.map(one,[(r,i,C) for i in C['sources']]):
   put(dst/(str(z['source'])+'.json'),z);ct.update(z['cost'])
   for g,t in z['metrics'].items():
    for k,n in t.items():rg[g][k].update(n)
   for k,v in z['examples'].items():examples.setdefault(k,v)
 put(dst/'all.json',dict(metrics=dict(rg),cost=ct,examples=examples))
if __name__=='__main__':main()
