from model428 import *
WINS=32
def prep_card(loc,sel,coin):
 ch,pred=policy_choices(loc,sel,coin)
 return dict(K=loc.pk.tolist(),values=loc.u.tolist(),L=loc.l.tolist(),exp_steps=loc.cost.tolist(),expected_conditional_info=loc.gain.tolist(),learned_target_minus_contrast=pred,choose=ch)
def work(i):
 o=P28/'blind1';st=world428(i,o);N,M,C,R,W,eq,rf,mi=models();bb=Archive(rf);fit=read(P28/'fit'/'model.json');sel,beta=fit['selector'],fit['beta'];B=eq[0];ct=Counter();ph=Counter();tm=time.monotonic();planning_ns=0
 for w in range(WINS):
  panels=panels19(st,w,'blind')
  for k in 'UT':
   fd=o/'capture'/str(i)/f'window_{w}_{k}';fd.mkdir()
   with gzip.open(fd/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as flog:
    mark=lambda tag,*a:obs_marker(flog,tag,*a)
    rows,cs,boards,n,gr=common19(st,panels,k,i,w,False,'blind',flog,N,M);ct.update(n);pp={u:v for u,v in public_batch(cs,gr,M,C,R,W,B).items() if not cs[u]['inc']};mark('ask4',{u:p['J'] for u,p in pp.items()})
    v4={};k4={};pre={};fcast={};desc={};once={};olds={};twice={};sel8={};lc={};pre9={};ends={}
    for u,p in pp.items():
     d=cs[u];j=d['job'];tar=d['tar'][p['J']];j.E.stage='prefix4_428';t=actual(j,4,[tar]);rows[u]['t4']=t;k4[u]=token(t,tar);v4[u]=initial424(eq,p,k4[u],process(t,tar),0);mark('r4',u,k4[u])
    mark('ask5',v4)
    for u,p in pp.items():
     d=cs[u];j=d['job'];v=v4[u];q=v['q'];ix=p['s'] if not q else 1-p['s'];tar=d['tar'][ix];j.E.stage='prefix5_428';t=actual(j,5,[tar]);rows[u]['t5']=t;k5=token(t,tar);x5=process(t,tar);b=disposition(v,k5,x5,B);mark('r5',u,k5,b['b']);sv=choose_stratum(b,public_coin(i,w,k,u));ct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']))
     if not sv:continue
     e=emb1(B,d);c=forecast_seal(rf.issue(e,p['j'],k4[u],q,k5,x5,b['m']),rf,mi);fcast[u]=dict(target=tar,contrast=d['tar'][1-ix],stratum=sv,total=int(v['sum_before']+DU[k5]),process=c);desc[u]=(e,rows[u]['g'],p['j'],q,k4[u],k5,c)
    mark('forecasts67',fcast)
    for u,z in fcast.items():
     j=cs[u]['job'];tar=z['target'];c=z['process'];j.E.stage='first_whole428';t=actual(j,6,[tar]);rows[u]['t6']=t;s=token(t,tar);x=int(event(process(t,tar),rf.rules[c['rule']]));once[u]=(s,x);mark('r6',u,s,x,second_forecast(c,s,x))
    mark('ask7',{u:z['target'] for u,z in fcast.items()})
    for u,z in fcast.items():
     j=cs[u]['job'];tar=z['target'];c=z['process'];j.E.stage='second_whole428';t=actual(j,7,[tar]);rows[u]['t7']=t;s=token(t,tar);x=int(event(process(t,tar),rf.rules[c['rule']]));old=action(c,*once[u],s,x,mi,z['total']);olds[u]=old;mark('r7',u,s,x,old)
     if DU[once[u][0]]==DU[s]==0:
      start=time.process_time_ns();loc=bb.local(*desc[u],old['posterior'] if old['winner'] is not None else c['pr']);lc[u]=loc;card=prep_card(loc,sel,public_coin(i,w,k,u,4288));planning_ns+=time.process_time_ns()-start;twice[u]=card
    mark('predict_before_any_eighth',twice)
    for u,card in twice.items():
     j=cs[u]['job'];tar=[fcast[u][key] for key in ('target','contrast')];j.E.stage='trial8_428';b,ref=original(j,8);bi=int(b['bit']);ch={name:int(tb[bi]) for name,tb in card['choose'].items()};mark('commit_route_before_either_probe',u,bi,b['sid'],ch);sel8[u]=ch;both={};zz={}
     for opt in sorted(set(ch.values())):
      sid,code=intervene(j,8,tar[opt],b,ref);both[tar[opt]]=sid;zz[opt]=code
     rows[u]['t8']=[b['sid'],ref['sid'],both];mark('bench8',u,zz)
     # Counterfactual forks see exactly one paid outcome. D=0 and D=1 live independently of held results.
     pred={};loc=lc[u]
     for opt in sorted(set(ch.values())):
      a,l=after8(loc,opt,zz[opt]);pred[opt]=dict(seen=a,L9=l.tolist())
     pre9[u]=pred
    mark('predict_ninth_before_target',pre9)
    for u,card in twice.items():
     j=cs[u]['job'];tar=fcast[u]['target'];j.E.stage='trial9_428';raw9,code=public_trial(j,9,tar);rows[u]['t9']=raw9;mark('r9',u,code);outs={}
     for opt,route in pre9[u].items():outs[opt]=result9(route['seen'],np.asarray(route['L9']),code,lc[u],opt,olds[u],mi,beta)
     ends[u]=dict(policy={name:outs[opt]['full'] for name,opt in sel8[u].items()},fork=outs,ordinary=outs[0]['ordinary'],fixed_masked=outs[0]['masked'],self_masked=outs[sel8[u]['adaptive']]['masked'])
    for u in fcast:
     if u not in ends:ends[u]=dict(no_extra=True,full=olds[u]['keep']['full'],ordinary=olds[u]['keep']['ordinary'])
    mark('lock_before_eval',ends)
    for u in fcast:
     j=cs[u]['job'];j.E.stage='future428';rows[u]['held']=[compact(actual(j,t,cs[u]['tar'])) for t in range(24,56)]
    mark('end428',len(fcast));dump(fd/'records.json',dict(rows=rows,funded=gr));ct.update(screen=len(pp),primary=sum(z['stratum']==1 for z in fcast.values()),secondary=sum(z['stratum']==2 for z in fcast.values()),paired_extra=len(twice),held=32*len(fcast));[ph.update(bd.ct) for bd in boards]
 return dict(i=i,counts=ct,physical=ph,selection_process_seconds=planning_ns/1e9,wall=time.monotonic()-tm)
if __name__=='__main__':
 o=P28/'blind1';fi=read(P28/'fit'/'model.json');assert fi['complete'] and all(sha(P28/n)==h for n,h in fi['code'].items());assert all(sha(Path(n))==h for n,h in fi['parents'].items());tm=time.monotonic();begin(o);dump(o/'start.json',dict(origin=842142800000,seed=42814671,workers=8,windows=WINS,plan=sha(P28/'PROTOCOL.md'),code=sha(P28/'trial428.py'),model=sha(P28/'fit'/'model.json'),zero_blind_updates=True))
 with ProcessPoolExecutor(8) as ex:rs=list(ex.map(work,range(8)))
 dump(o/'exit.json',dict(complete=True,workers=rs,wall=time.monotonic()-tm));print([(v['i'],v['counts']) for v in rs],flush=True)
