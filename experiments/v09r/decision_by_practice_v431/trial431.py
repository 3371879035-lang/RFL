from decision431 import *
WINS=64
def work(i):
 o=P31/'blind1';st=world431(i,o);N,M,C,R,W,eq,rf,mi=models();bb=Archive(rf);fit=read(P29/'fit'/'model.json');hist=Rehearsal();net=Net();scale=read(P30/'cal'/'fit.json')['scale'];heads=read(P31/'fit'/'model.json');head_ns=0;beta=fit['beta'];B=eq[0];ct=Counter();ph=Counter();tm=time.monotonic();planning_ns=0
 for w in range(WINS):
  panels=panels19(st,w,'blind')
  for k in 'UT':
   fd=o/'capture'/str(i)/f'window_{w}_{k}';fd.mkdir()
   with gzip.open(fd/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as flog:
    mark=lambda tag,*a:obs_marker(flog,tag,*a)
    rows,cs,boards,n,gr=common19(st,panels,k,i,w,False,'blind',flog,N,M);ct.update(n);pp={u:v for u,v in public_batch(cs,gr,M,C,R,W,B).items() if not cs[u]['inc']};mark('ask4',{u:p['J'] for u,p in pp.items()})
    v4={};k4={};pre={};fcast={};desc={};once={};olds={};twice={};sel8={};lc={};pre9={};ends={};tickets={};consult={};ev7={}
    for u,p in pp.items():
     d=cs[u];j=d['job'];tar=d['tar'][p['J']];j.E.stage='prefix4_431';t=actual(j,4,[tar]);rows[u]['t4']=t;k4[u]=token(t,tar);v4[u]=initial424(eq,p,k4[u],process(t,tar),0);mark('r4',u,k4[u])
    mark('ask5',v4)
    for u,p in pp.items():
     d=cs[u];j=d['job'];v=v4[u];q=v['q'];ix=p['s'] if not q else 1-p['s'];tar=d['tar'][ix];j.E.stage='prefix5_431';t=actual(j,5,[tar]);rows[u]['t5']=t;k5=token(t,tar);x5=process(t,tar);b=disposition(v,k5,x5,B);mark('r5',u,k5,b['b']);sv=choose_stratum(b,public_coin(i,w,k,u));ct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']))
     if not sv:continue
     e=emb1(B,d);c=forecast_seal(rf.issue(e,p['j'],k4[u],q,k5,x5,b['m']),rf,mi);fcast[u]=dict(target=tar,contrast=d['tar'][1-ix],stratum=sv,total=int(v['sum_before']+DU[k5]),process=c);desc[u]=(e,rows[u]['g'],p['j'],q,k4[u],k5,c)
    mark('forecasts67',fcast)
    for u,z in fcast.items():
     j=cs[u]['job'];tar=z['target'];c=z['process'];j.E.stage='first_whole431';t=actual(j,6,[tar]);rows[u]['t6']=t;s=token(t,tar);x=int(event(process(t,tar),rf.rules[c['rule']]));once[u]=(s,x);mark('r6',u,s,x,second_forecast(c,s,x))
    mark('ask7',{u:z['target'] for u,z in fcast.items()})
    for u,z in fcast.items():
     j=cs[u]['job'];tar=z['target'];c=z['process'];j.E.stage='second_whole431';t=actual(j,7,[tar]);rows[u]['t7']=t;s=token(t,tar);x=int(event(process(t,tar),rf.rules[c['rule']]));old=action(c,*once[u],s,x,mi,z['total']);olds[u]=old;ev7[u]=x;mark('r7',u,s,x,old)
     if DU[once[u][0]]==DU[s]==0:
      start=time.process_time_ns();post=old['posterior'] if old['winner'] is not None else c['pr'];loc=bb.local(*desc[u],post);lc[u]=loc;card=card429(loc,desc[u],post,old,mi,fit,hist,public_coin(i,w,k,u,4288));planning_ns+=time.process_time_ns()-start;twice[u]=card
    mark('predict_before_any_eighth',twice)
    for u,card in twice.items():
     j=cs[u]['job'];tar=[fcast[u][key] for key in ('target','contrast')];j.E.stage='trial8_431';b,ref=original(j,8);bi=int(b['bit']);ch={name:int(tb[bi]) for name,tb in card['choose'].items()};mark('commit_route_before_either_probe',u,bi,b['sid'],ch);sel8[u]=ch;both={};zz={};measured={};st_head=time.process_time_ns();e,g,_,q,*_=desc[u];asks={opt:choose_read(net,e,g,q,opt,bi,lc[u],public_coin(i,w,k,u,4305+opt)%24) for opt in sorted(set(ch.values()))};head_ns+=time.process_time_ns()-st_head;mark('precommit_process430',u,asks)
     for opt in sorted(set(ch.values())):
      sid,code,measured[opt]=witnessed_probe(j,8,tar[opt],b,ref,asks[opt]);both[tar[opt]]=sid;zz[opt]=code
     rows[u]['t8']=[b['sid'],ref['sid'],both];mark('bench8',u,zz);mark('one_prechosen_read_per_fork',u,measured)
     # Counterfactual forks see exactly one paid outcome. D=0 and D=1 live independently of held results.
     pred={};loc=lc[u]
     for opt in sorted(set(ch.values())):
      a,l=after8(loc,opt,zz[opt]);st_head=time.process_time_ns();mid=next_read(net,desc[u],opt,zz[opt],asks[opt],measured[opt],a,l,loc,scale);head_ns+=time.process_time_ns()-st_head;pred[opt]=dict(seen=a,L9=l.tolist(),mid=mid)
     pre9[u]=pred;consult[u]=(asks,measured,zz)
    mark('predict_ninth_before_target',pre9)
    for u,card in twice.items():
     j=cs[u]['job'];tar=fcast[u]['target'];j.E.stage='trial9_431';raw9,code=public_trial(j,9,tar);rows[u]['t9']=raw9;mark('r9',u,code);outs={};with_read={}
     for opt,route in pre9[u].items():
      outs[opt]=result9(route['seen'],np.asarray(route['L9']),code,lc[u],opt,olds[u],mi,beta);with_read[opt]=finish_read(outs[opt],route['mid'],code,lc[u],scale)
     ends[u]=dict(process430=with_read,policy={name:outs[opt]['full'] for name,opt in sel8[u].items()},fork=outs,confirmation_only=confirm_only(lc[u],olds[u],mi,beta,code),ordinary=outs[0]['ordinary'],fixed_masked=outs[0]['masked'],self_masked=outs[sel8[u]['adaptive']]['masked'])
     opt=sel8[u]['adaptive'];asks,ms,zz=consult[u];a=outs[opt];rd=with_read[opt]['choice'];cx=context(a,rd,asks[opt],ms[opt]['choice']['event'],desc[u][3],desc[u][1],opt,once[u][1],ev7[u],olds[u],zz[opt],code);tickets[u]=ticket(cx,a['full'],rd['keep'],heads)
    mark('seal_actions_and_test_predictions431',tickets)
    for u,tkt in tickets.items():
     j=cs[u]['job'];net10=None
     if tkt['eligible']:
      j.E.stage='retest10_431';raw10,cd=public_trial(j,10,fcast[u]['target']);rows[u]['t10']=raw10;mark('r10_431',u,cd);net10=cd//16-2
     z=ends[u];ad=sel8[u]['adaptive'];out0=z['fork'][0];ordinarysum=olds[u]['ordinary_sum']+out0['r8']['net']+out0['r9']['net'];z['decision431']=settle(tkt,net10,ordinarysum,z['process430'][ad]['random']['keep'])
    for u in fcast:
     if u not in ends:ends[u]=dict(no_extra=True,full=olds[u]['keep']['full'],ordinary=olds[u]['keep']['ordinary'])
    mark('lock_before_eval',ends)
    for u in fcast:
     j=cs[u]['job'];j.E.stage='future431';rows[u]['held']=[compact(actual(j,t,cs[u]['tar'])) for t in range(24,56)]
    mark('end431',len(fcast));dump(fd/'records.json',dict(rows=rows,funded=gr));ct.update(screen=len(pp),primary=sum(z['stratum']==1 for z in fcast.values()),secondary=sum(z['stratum']==2 for z in fcast.values()),paired_extra=len(twice),held=32*len(fcast));[ph.update(bd.ct) for bd in boards]
 return dict(i=i,counts=ct,physical=ph,selection_process_seconds=planning_ns/1e9,process_prediction_cpu=head_ns/1e9,wall=time.monotonic()-tm)

if __name__=='__main__':
 o=P31/'blind1';cal=read(P30/'cal'/'fit.json');assert cal['complete'] and all(sha(P30/n)==h for n,h in cal['code'].items()) and all(sha(Path(n))==h for n,h in cal['parents'].items());v29=read(P29/'fit'/'model.json');assert all(sha(P29/n)==h for n,h in v29['code'].items()) and all(sha(Path(n))==h for n,h in v29['parents'].items());h=read(P31/'fit'/'model.json');assert h['complete'] and all(sha(P31/n)==v for n,v in h['code'].items()) and all(sha(Path(n))==v for n,v in h['parents'].items());tm=time.monotonic();begin(o);dump(o/'start.json',dict(origin=902143100000,seed=43136017,workers=8,windows=WINS,plan=sha(P31/'PROTOCOL.md'),code=sha(P31/'trial431.py'),model=sha(P31/'fit'/'model.json'),reader=sha(P30/'cal'/'fit.json'),frozen_route=sha(P29/'fit'/'model.json'),zero_blind_updates=True))
 with ProcessPoolExecutor(8) as ex:rs=list(ex.map(work,range(8)))
 dump(o/'exit.json',dict(complete=True,workers=rs,wall=time.monotonic()-tm));print([(v['i'],v['counts']) for v in rs],flush=True)
