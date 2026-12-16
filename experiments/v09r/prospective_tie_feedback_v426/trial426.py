from model426 import *
def models():
 eq=loadall();rf=Forecaster();m=read(P26/'fit'/'model.json');assert m['complete'] and all(sha(P26/n)==h for n,h in m['versions'].items());return base_net(),oldactor(False),learned(False),loader(False),weights421(False),eq,rf,m
def forecast_seal(c,rf,settings):
 a=routes(c,settings['tau'],settings['beta'],settings['kappa']);l=np.asarray(c['L']);return dict(**c,wording=docrule(rf.rules[c['rule']]),next_given_first_and_two_ties=(l/l.sum(2,keepdims=True)).tolist(),presealed_winner=np.where(a['gate'],a['winner'],-1).tolist(),presealed_value=a['value'].tolist(),presealed_retain=(a['value']>0).astype(int).tolist())
def second_forecast(c,k,x):
 if DU[k]!=0:return dict(applicable=False,reason='first_not_tie')
 return dict(applicable=True,conditional_on_second_also_tying=True,first_event=x,next_by_hypothesis=[h[x] for h in c['next_given_first_and_two_ties']])
def work(i):
 o=P26/'blind1';st=world426(i,o);N,M,C,R,W,eq,rf,mi=models();B=eq[0];ct=Counter();ph=Counter();tm=time.monotonic()
 for w in range(32):
  panels=panels19(st,w,'blind')
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
    rows,cs,boards,n,gr=common19(st,panels,k,i,w,False,'blind',log,N,M);ct.update(n);pp={u:p for u,p in public_batch(cs,gr,M,C,R,W,B).items() if not cs[u]['inc']};obs_marker(log,'ticket426',{u:p['J'] for u,p in pp.items()});v4={};k4={};chosen={};sums={};strata={};cards={};first={};ac={}
    for u,p in pp.items():
     d=cs[u];j=d['job'];target=d['tar'][p['J']];j.E.stage='prefix4_426';t=actual(j,4,[target]);rows[u]['t4']=t;k4[u]=token(t,target);obs_marker(log,'prefix4seen',u,k4[u]);v4[u]=initial424(eq,p,k4[u],process(t,target),0)
    obs_marker(log,'prefix5ask',v4)
    for u,p in pp.items():
     d=cs[u];j=d['job'];v=v4[u];q=v['q'];target=d['tar'][p['s'] if q==0 else 1-p['s']];j.E.stage='prefix5_426';t=actual(j,5,[target]);rows[u]['t5']=t;k5=token(t,target);x5=process(t,target);b=disposition(v,k5,x5,B);obs_marker(log,'prefix5seen',u,k5,b['b']);sv=choose_stratum(b,public_coin(i,w,k,u));ct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']))
     if not sv:continue
     chosen[u]=target;sums[u]=int(v['sum_before']+DU[k5]);strata[u]=sv;c=rf.issue(emb1(B,d),p['j'],k4[u],q,k5,x5,b['m']);cards[u]=forecast_seal(c,rf,mi)
    obs_marker(log,'predict_before_either',{u:[chosen[u],strata[u],sums[u],c] for u,c in cards.items()})
    for u,c in cards.items():
     j=cs[u]['job'];g=chosen[u];j.E.stage='first_whole426';t=actual(j,6,[g]);rows[u]['test6']=t;s=token(t,g);x=int(event(process(t,g),rf.rules[c['rule']]));first[u]=s,x;obs_marker(log,'first_seen_next_prediction',u,s,x,second_forecast(c,s,x))
    obs_marker(log,'second_whole',chosen)
    for u,c in cards.items():
     j=cs[u]['job'];g=chosen[u];j.E.stage='second_whole426';t=actual(j,7,[g]);rows[u]['test7']=t;s=token(t,g);x=int(event(process(t,g),rf.rules[c['rule']]));obs_marker(log,'second_seen',u,s,x);ac[u]=action(c,*first[u],s,x,mi,sums[u])
    obs_marker(log,'locked_before_any_check',ac)
    for u,c in cards.items():
     j=cs[u]['job'];g=chosen[u];j.E.stage='shadow426';rows[u]['shadow']=[actual(j,t,[g]) for t in range(20,24)]
    obs_marker(log,'shadow_done',len(cards))
    for u in cards:
     j=cs[u]['job'];j.E.stage='future426';rows[u]['held']=[compact(actual(j,t,cs[u]['tar'])) for t in range(24,56)]
    obs_marker(log,'end426',len(cards));dump(fo/'records.json',dict(rows=rows,funded=gr));ct.update(screen=len(pp),primary=sum(v==1 for v in strata.values()),secondary=sum(v==2 for v in strata.values()),process_checks=4*len(cards),held_pairs=32*len(cards));[ph.update(bd.ct) for bd in boards]
 return dict(i=i,counts=ct,physical=ph,wall=time.monotonic()-tm)
if __name__=='__main__':
 o=P26/'blind1';begin(o);mi=read(P26/'fit'/'model.json');assert mi['complete'];tm=time.monotonic();dump(o/'start.json',dict(study='prospective_tie_feedback',seed=42619071,origin=802142600000,windows=32,ids=list(range(8)),fit=sha(P26/'fit'/'model.json'),code={n:sha(P26/n) for n in ('PROTOCOL.md','MODEL.md','source426.py','archive426.py','model426.py','fit426.py','trial426.py','audit426.py')}))
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(work,range(8)))
 dump(o/'exit.json',dict(complete=True,workers=rs,wall=time.monotonic()-tm));print([(v['i'],v['counts']) for v in rs],flush=True)
