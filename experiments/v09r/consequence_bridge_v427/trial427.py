from bridge427 import *
WINS=24
def work(i):
 o=P27/'blind1';st=world427(i,o);N,M,C,R,W,eq,rf,mi=models();bb=Bridge(rf);alpha=read(P27/'fit'/'model.json')['alpha'];B=eq[0];ct=Counter();ph=Counter();tm=time.monotonic()
 for w in range(WINS):
  panels=panels19(st,w,'blind')
  for k in 'UT':
   fd=o/'capture'/str(i)/f'window_{w}_{k}';fd.mkdir()
   with gzip.open(fd/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,boards,n,gr=common19(st,panels,k,i,w,False,'blind',f,N,M);ct.update(n);pp={u:p for u,p in public_batch(cs,gr,M,C,R,W,B).items() if not cs[u]['inc']};obs_marker(f,'ticket427',{u:p['J'] for u,p in pp.items()})
    v4={};k4={};chosen={};first={};old={};second={};receipts={};acts={};seals={};twice={}
    for u,p in pp.items():
     d=cs[u];j=d['job'];tar=d['tar'][p['J']];j.E.stage='prefix4_427';t=actual(j,4,[tar]);rows[u]['t4']=t;k4[u]=token(t,tar);v4[u]=initial424(eq,p,k4[u],process(t,tar),0);obs_marker(f,'r4',u,k4[u])
    obs_marker(f,'ask5',v4)
    for u,p in pp.items():
     d=cs[u];j=d['job'];v=v4[u];q=v['q'];tar=d['tar'][p['s'] if q==0 else 1-p['s']];j.E.stage='prefix5_427';t=actual(j,5,[tar]);rows[u]['t5']=t;k5=token(t,tar);x5=process(t,tar);b=disposition(v,k5,x5,B);obs_marker(f,'r5',u,k5,b['b']);sv=choose_stratum(b,public_coin(i,w,k,u));ct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']))
     if not sv:continue
     e=emb1(B,d);g=rows[u]['g'];c=forecast_seal(rf.issue(e,p['j'],k4[u],q,k5,x5,b['m']),rf,mi);dm=bb.issue(e,g,p['j'],q,k4[u],k5,c);chosen[u]=tar
     seals[u]=dict(target=tar,stratum=sv,total=int(v['sum_before']+DU[k5]),goal=g,process=c,bridge=dm,consequence_if_H=[concise(dm,ph,g) for ph in np.eye(3)])
    obs_marker(f,'predict_before_both',seals)
    for u,tar in chosen.items():
     j=cs[u]['job'];c=seals[u]['process'];j.E.stage='first_whole427';t=actual(j,6,[tar]);rows[u]['t6']=t;s=token(t,tar);e=int(event(process(t,tar),rf.rules[c['rule']]));first[u]=s,e;obs_marker(f,'r6',u,s,e,second_forecast(c,s,e))
    obs_marker(f,'ask7',chosen)
    for u,tar in chosen.items():
     j=cs[u]['job'];c=seals[u]['process'];j.E.stage='second_whole427';t=actual(j,7,[tar]);rows[u]['t7']=t;s=token(t,tar);e=int(event(process(t,tar),rf.rules[c['rule']]));second[u]=s,e;old[u]=a=action(c,*first[u],s,e,mi,seals[u]['total']);obs_marker(f,'r7',u,s,e,a)
     if DU[first[u][0]]==DU[s]==0:
      p=a['posterior'] if a['winner'] is not None else c['pr'];twice[u]=concise(seals[u]['bridge'],p,seals[u]['goal'])
    obs_marker(f,'predict_before_third',twice)
    for u,forecast in twice.items():
     j=cs[u]['job'];j.E.stage='third_whole427';raw8,code=public_trial(j,8,chosen[u]);rows[u]['t8']=raw8;receipts[u]=code;obs_marker(f,'r8',u,code)
    for u,tar in chosen.items():acts[u]=decide(seals[u]['process'],seals[u]['bridge'],old[u],first[u][0],second[u][0],receipts.get(u),mi,alpha)
    obs_marker(f,'lock_before_any_verification',acts)
    for u in twice:
     j=cs[u]['job'];j.E.stage='shadow427';rows[u]['shadow']=[actual(j,t,[chosen[u]]) for t in range(20,24)]
    obs_marker(f,'after_shadow',len(twice))
    for u in chosen:
     j=cs[u]['job'];j.E.stage='future427';rows[u]['held']=[compact(actual(j,t,cs[u]['tar'])) for t in range(24,56)]
    obs_marker(f,'end427',len(chosen));dump(fd/'records.json',dict(rows=rows,funded=gr));ct.update(screen=len(pp),primary=sum(s['stratum']==1 for s in seals.values()),secondary=sum(s['stratum']==2 for s in seals.values()),third=len(twice),shadow=4*len(twice),held=32*len(chosen));[ph.update(bd.ct) for bd in boards]
 return dict(i=i,counts=ct,physical=ph,wall=time.monotonic()-tm)
if __name__=='__main__':
 o=P27/'blind1';mf=P27/'fit'/'model.json';m=read(mf);assert m['complete'] and all(sha(P27/n)==v for n,v in m['sources'].items());begin(o);tm=time.monotonic()
 dump(o/'start.json',dict(seed=42719071,origin=822142700000,windows=WINS,ids=list(range(8)),process_model=sha(P26/'fit'/'model.json'),bridge_model=sha(mf),code={n:sha(P27/n) for n in ('PROTOCOL.md','MODEL.md','archive427.py','bridge427.py','fit427.py','trial427.py')}))
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(work,range(8)))
 dump(o/'exit.json',dict(complete=True,workers=rs,wall=time.monotonic()-tm));print([(v['i'],v['counts']) for v in rs],flush=True)
