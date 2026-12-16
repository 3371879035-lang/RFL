from program_raw398 import *
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib
def one(args):
 r,i,C=args;d0=r/str(i);M=defaultdict(lambda:defaultdict(Counter));before={} ;library={k:defaultdict(list) for k in K};questions={k:([],[]) for k in K};oldfits={};cases={};cost=Counter();unique={k:set() for k in K}
 def agg(s,k,**a):M[s][k].update(a)
 seq=[('cal','practice',j) for j in range(C['cal'])]+[('questions','practice',j+C['cal']) for j in range(C['study'])]+[('trial','trial',0)]+[('blind','blind',j) for j in range(C['blind'])]
 for stage,ph,j in seq:
  d=d0/f'{j:03}_{ph}';read=lambda n:J(d/(n+'.json'));p=Panel(d,stage);co=read('cost')['counts'];cost.update(co);tc=Counter()
  if stage=='cal':data=read('ordinary_randomized_programs')
  elif stage=='questions':
   sp,src,don,win,aq,res,fr,ti,end,grade=map(read,['paired_slate_before_any_outcomes','sources_chosen','donor_actual_and_first_witness_program','observed_first_witness','new_literal_before_purchase','new_literal_outcomes','frozen_programs_before_third_receipt','third_actual_receipt_and_submissions','actual_third_policy_outputs','complete_third_grading_and_label'])
  else:
   names,play,gr,ad=map(read,['after_receipt_issued_before_any_trial_end','tried_complete_actions','held_grading','admission_before_opening_targets']);assert ad==before
   if stage=='trial':
    saved=J(d0/'tested_library_before_trial.json');assert saved=={k:{str(gg):v for gg,v in x.items()} for k,x in library.items()}
   choices={}
  for k in K:
   z=p.info[k];roots=z['root'];b=z['b'];g=z['g'];assert len(set(roots))==len(roots) and not unique[k].intersection(roots);unique[k].update(roots)
   if stage=='cal':
    for hh,rec in enumerate(data[k]):
     assert rec['h']==hh and roots[hh]==rec['root'];v=p.delta(k,hh,rec['actual'],rec['B'],['ordinary']);assert np.isfinite(v).all()
    agg('cal',k,n=len(roots));continue
   if stage=='questions':
    pool=sp[k];S,W,T=[set(pool[n]) for n in ('src','w','third')];assert len(S)+len(W)+len(T)==len(S|W|T)==len(roots)
    s0=src[k];assert set(map(int,s0['ordinary']))==S
    for hh,row in s0['ordinary'].items():p.read(k,int(hh),4,row,['ordinary'])
    m=len(s0['picks']);assert all(len(o[k])==m for o in [don,win,aq,res,fr,ti,end,grade]) and len(pool['tickets'])==m;nt=len(questions[k][1]);nn=0
    for ix,(o,t0,ds,w0,q,rs,pr,nom,term,gg) in enumerate(zip(s0['picks'],pool['tickets'],don[k],win[k],aq[k],res[k],fr[k],ti[k],end[k],grade[k])):
     h,w,t=[o[n] for n in ('h','w','t')];assert {nm:o[nm] for nm in ('h','w','t')} in t0['options'] and h in S and w in W and t in T and all(z['reach'][f] and b[f]==b[h] and g[h]==g[f] for f in (h,w,t))
     assert o['why']!='failure' or not (s0['ordinary'][str(h)]['bit']&g[h]);assert o['why']!='scheduled' or all(o[n]==t0['options'][t0['scheduled']][n] for n in ('h','w','t'))
     assert ds['h']==h and w0['w']==q['w']==w and nom['t']==gg['t']==t and gg['root']==int(roots[t])
     sy=p.delta(k,h,ds['actual'],ds['B'],['ordinary','source']);assert ds['program']==top(sy) and np.array_equal(ds['y'],sy)
     wy=p.delta(k,w,w0['actual'],w0['B'],['first_witness']);assert np.allclose(wy,np.asarray(w0['y'],float),equal_nan=True)
     pe=int(b[t]);nat=p.obs[k,w,pe][1]['nat'];ntar=p.obs[k,t,pe][1]['nat'];assert p.obs[k,t,pe][0]=='third_receipt'
     av=[a for a in range(4) if np.isnan(wy[a])] if nat>=0 else [];assert q['available']==av and (not av)==(not q['indices']);assert q['old_labels']==nt
     scores=np.array(q['score']);xp=np.array(q['x']);vs=np.zeros(4)
     if k in oldfits:
      mu,sd,coef,bias=oldfits[k];vs=(xp-mu)/sd@coef+bias
     assert np.allclose(vs,scores,atol=2e-6)
     if av:
      inds=q['indices'];assert set(inds)==set(N)==set(rs);rr=av[min(len(av)-1,int(t0['coin']*len(av)))];assert inds['random']==rr and inds['ground']==max(av,key=lambda a:q['ground'][a]) and inds['value']==(rr if t0['explore']<.25 or np.ptp(vs[av])<1e-12 else max(av,key=lambda a:vs[a]))
      for name,ask in inds.items():assert ask in av;p.read(k,w,ask,rs[name],['paid_question']);tc[k+'/'+name+'/answers']+=1;tc[k+'/'+name+'/question_steps']+=rs[name]['steps']
     assert nom['choices'].keys()==term.keys();a0={};ys={};td=p.delta(k,t,gg['actual'],gg['B'],['third_action','third_grade']);assert np.isfinite(td).all()
     for name,ac in nom['choices'].items():
      if name!='old_neural':
       a,y=action(pr[name],nom['x']);assert ac==a;ys[name]=y
      a0[name]=ac;ob=p.read(k,t,ac,term[name],['third_action']);assert term[name]['id']==getv(gg['actual'],ac)['id']
      util=td[ac];mse=float(np.mean((td[:4]-ys[name][:4])**2)) if name in ys else 0.
      agg('third',k+'/'+name,n=1,net=int(util),help=int(util>0),harm=int(util<0),ceiling=int(td.max()),reach_opportunity=int(td.max()>0),got_best=int(td[ac]==td.max() and td.max()>0),factual_loss=mse)
     compute=lambda nm:np.mean((td[:4]-ys[nm][:4])**2);gain=float(compute('before')-compute('value'));assert np.isclose(gain,gg['gain'],atol=1e-6)
     if av:questions[k][0].append(xp[inds['value']]);questions[k][1].append(gain);nn+=1
     def phys(a):return -3 if ntar<0 else ntar if a==4 else a
     fals=np.isfinite(wy[ds['program']]) and wy[ds['program']]<0
     extra=False if not av else bool(U(w0['B']['bit'],rs['value']['bit'],int(g[w]))-U(w0['B']['bit'],getv(w0['actual'],4)['bit'],int(g[w]))!=sy[inds['value']])
     agg('inquiry',k,n=1,paid=int(bool(av)),failure=int(o['why']=='failure'),donor_changed=int(ds['program']!=4),old_recommendation_worse_here=int(fals),paid_answer_contradicts_source=int(extra),value_not_ground=int(bool(av) and inds['value']!=inds['ground']),value_not_random=int(bool(av) and inds['value']!=inds['random']))
     for name in N+['conditional','before','flat','wrong_answer']:
      pp=pr[name];agg('representation',k+'/'+name,n=1,conditional=int(pp['lo']!=pp['hi']),projection=int(pp['kind']=='projection'),axis=int(pp['kind']=='axis'))
     for name,ctl in [('value','before'),('value','wrong_answer'),('value','flat'),('value','ground'),('value','random'),('value','source'),('value','old_neural'),('value','keep'),('conditional','value'),('before','source')]:
      dlt=int(td[a0[name]]-td[a0[ctl]]);dg=float(compute(ctl)-compute(name)) if ctl in ys else 0.;ch=phys(a0[name])!=phys(a0[ctl])
      for label in ['all']+(['witness_contradiction'] if extra else ['same_or_no_new_fact'])+(['physical_opportunity'] if td.max()>0 else []):
       agg('paired',k+'/'+name+':'+ctl+'/'+label,n=1,changed=int(ch),help=int(dlt>0),harm=int(dlt<0),net=dlt,predict_gain=dg)
      if name=='value' and ctl in ('before','wrong_answer') and dlt:
       ex=k+'/'+name+':'+ctl+('/help' if dlt>0 else '/harm')
       if ex not in cases:cases[ex]=dict(source=i,wave=j,roots=[int(roots[z0]) for z0 in [h,w,t]],h=h,w=w,t=t,g=int(g[t]),donor_effects=sy.tolist(),witness_before=w0['y'],extra_request=q['indices'],extra_answers=rs,third_natural=ntar,requests=[a0[ctl],a0[name]],executed=[phys(a0[ctl]),phys(a0[name])],y=td.tolist(),gain=dlt,new_kind=pr[name]['kind'],coordinate=pr[name]['cut'],threshold=pr[name]['edge'])
     G=int(b[h])*4+int(g[h])
     for name,rule in pr.items():
      if name in (*N,'conditional','before'):library[k][G].append(dict(id=f'{j}.{ix}.{name}',role=name,rule=rule,test=[h,w,int(roots[t])],attained=float(td[a0[name]])))
    if len(questions[k][1]):oldfits[k]=regr(*questions[k])
   else:
    if k not in choices:choices[k]={}
    group_s={};whole=gr[k]['rows'];assert len(whole)==len(roots)
    for h,(o,t,a) in enumerate(zip(whole,names[k],play[k])):
     G=int(b[h])*4+int(g[h]);assert o['root']==roots[h] and G==t['g'];cmd=t['commands'];ob=p.obs[k,h,int(b[h])][1];sco=group_s.setdefault(G,Counter());td=p.delta(k,h,o['actual'],o['B'],['held_actions','held_grade']);x=t['actual_receipt_x'];lib={row['id']:row['rule'] for row in library[k][G]} if G in library[k] else {}
     for nm,ac in cmd.items():
      id0=nm if stage=='trial' else ad[k].get(str(G),{}).get(nm,nm if nm in ('natural','old_r','neural') else 'natural')
      if id0 in lib:assert action(lib[id0],x)[0]==ac
      if id0=='natural':assert ac==4
      if id0=='old_r':assert ac==(ob['resp'] if ob['resp']>=0 else 4)
      p.read(k,h,ac,getv(a,ac),['held_actions']);assert getv(a,ac)['id']==getv(o['actual'],ac)['id'];sco[nm]+=int(td[ac])
      if stage=='blind' or nm in ('old_r','neural','natural'):
       agg(stage,k+'/'+nm,n=1,net=int(td[ac]),help=int(td[ac]>0),harm=int(td[ac]<0),attained=int(td.max()>0 and td[ac]==td.max()),possible=int(td.max()>0),opportunity_sum=int(td.max()),net_vs_neural=int(td[ac]-td[cmd['neural']]),net_vs_old_r=int(td[ac]-td[cmd['old_r']]),missing_group=int(stage=='blind' and str(G) not in ad[k]))
    assert {str(key):val for key,val in group_s.items()}==gr[k]['tot']
    if stage=='trial':
     for G,cc in group_s.items():
      base=['natural','old_r','neural'];rr=library[k].get(G,[]);choices[k][str(G)]={'selected':max(base+[v['id'] for v in rr],key=cc.get)}
      for role in (*N,'before','conditional'):choices[k][str(G)][role+'_library']=max(base+[v['id'] for v in rr if v['role']==role],key=cc.get)
  if stage=='questions':
   for key,aa in tc.items():assert aa==co[key]
  if stage=='trial':before=choices;assert before==J(d0/'whole_selection_before_blind.json')
  p.costcheck()
 assert cost==J(d0/'end.json')['cost']
 return i,{s:dict(t) for s,t in M.items()},cases,dict(cost),before
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);r=P/ap.parse_args().run;C=J(r/'start.json')['cfg'];assert J(r/'exit.json')['complete'];out=r/'readout';out.mkdir();data=[];full=defaultdict(lambda:defaultdict(Counter));ex={};tc=Counter()
 with ProcessPoolExecutor(max_workers=min(3,len(C['sources']))) as pool:
  for i,o,c,co,ad in pool.map(one,[(r,i,C) for i in C['sources']]):
   store(out/(str(i)+'.json'),dict(metrics=o,examples=c,cost=co,admission=ad));tc.update(co);ex.update({a:v for a,v in c.items() if a not in ex})
   for s,rr in o.items():
    for k,v in rr.items():full[s][k].update(v)
   data.append(i)
 store(out/'all.json',dict(scope='Independent stored trajectory/commit-order/action audit; real common thirds and separate trial/blind. Paired environments, not independent seeds per ticket.',sources=data,metrics=full,examples=ex,cost=tc));print('sources',data,'unique paid episodes and steps',tc['episodes'],tc['steps'])
if __name__=='__main__':main()

