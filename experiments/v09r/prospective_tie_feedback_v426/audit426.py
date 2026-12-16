from trial426 import *
from read419 import opening,verify_trip,fresh
def observe(i):
 o=P26/'blind1';N,M,C,R,W,eq,rf,mi=models();B=eq[0];nct=Counter();ph=Counter();ids=set();bill=Counter();rows=[];tm=time.monotonic()
 for w in range(32):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';raw,marks,d,g,cs,n,phys,pre=opening(fo,i,k,w,False,'blind',N,M);nct.update(n);ph.update(phys);bill.update(pre);ids.update(r['rt'] for r in d['rows'].values());pp={u:p for u,p in public_batch(cs,g,M,C,R,W,B).items() if not cs[u]['inc']};one=lambda nm:next((l,a[1]) for l,a in marks if a[0]==nm);obs=lambda nm:{a[1]:(l,*a[2:]) for l,a in marks if a[0]==nm};a4,v4=one('ticket426');a5,v5=one('prefix5ask');a6,s6=one('predict_before_either');a7,s7=one('second_whole');lock,ac=one('locked_before_any_check');mid,nsh=one('shadow_done');end,nend=one('end426');o4,o5,o6,o7=[obs(nm) for nm in ('prefix4seen','prefix5seen','first_seen_next_prediction','second_seen')];assert one('fund19')[0]<a4<a5<a6<a7<lock<mid<end and set(pp)==set(v4)==set(v5)==set(o4)==set(o5) and set(s6)==set(s7)==set(ac)==set(o6)==set(o7) and nsh==nend==len(ac)
   assert set(ac)=={u for u,r in d['rows'].items() if any(nm in r for nm in ('test6','test7','shadow','held'))}
   for u,p in pp.items():
    r=d['rows'][u];c=cs[u];R0=raw[int(u.split(':')[0])];ps=c['ps'];ta=c['tar'];jj=ta[p['J']];t=r['t4'];l4,k4=o4[u];bt=verify_trip(R0,k,r,t,ps,4,a4,l4,'prefix4_426');assert l4<a5 and set(bt)=={jj} and p['J']==v4[u] and k4==token(t,jj);v=initial424(eq,p,k4,process(t,jj),0);assert v==v5[u];bill['t4']+=bt[jj]
    idx=p['s'] if v['q']==0 else 1-p['s'];tar=ta[idx];t=r['t5'];l5,k5,bc=o5[u];bt=verify_trip(R0,k,r,t,ps,5,a5,l5,'prefix5_426');assert l5<a6 and set(bt)=={tar} and k5==token(t,tar);x5=process(t,tar);b=disposition(v,k5,x5,B);assert bc==b['b'];bill['t5']+=bt[tar];sv=choose_stratum(b,public_coin(i,w,k,u));nct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']));assert bool(sv)==(u in s6)
    if not sv:continue
    ca=rf.issue(emb1(B,c),p['j'],k4,v['q'],k5,x5,b['m']);card=forecast_seal(ca,rf,mi);rule=rf.rules[card['rule']];total=int(v['sum_before']+DU[k5]);assert s6[u]==[tar,sv,total,card] and s7[u]==tar
    l6,k6,e6,f2=o6[u];t=r['test6'];b6=verify_trip(R0,k,r,t,ps,6,a6,l6,'first_whole426');x6=process(t,tar);assert l6<a7 and set(b6)=={tar} and k6==token(t,tar) and e6==int(event(x6,rule)) and f2==second_forecast(card,k6,e6)
    l7,k7,e7=o7[u];t=r['test7'];b7=verify_trip(R0,k,r,t,ps,7,a7,l7,'second_whole426');x7=process(t,tar);assert l7<lock and set(b7)=={tar} and k7==token(t,tar) and e7==int(event(x7,rule));chosen=action(card,k6,e6,k7,e7,mi,total);assert chosen==ac[u]
    tie=DU[k6]==DU[k7]==0
    if tie:assert card['presealed_retain'][e6][e7]==chosen['keep']['full'] and card['presealed_winner'][e6][e7]==(-1 if chosen['winner'] is None else chosen['winner'])
    sh=[];scost=0
    for z,t in enumerate(r['shadow'],20):
     bt=verify_trip(R0,k,r,t,ps,z,lock,mid,'shadow426');assert set(bt)=={tar};scost+=bt[tar];sh.append(process(t,tar))
    assert len(sh)==4;sh=np.array(sh);hh=int(fingerprint(sh,rule));observed=sh[:,3]>0;hit=sh[:,12+rule['d']]*rule['ds']>rule['cut'];shadow_counts=[int((observed&hit).sum()),int((observed&~hit).sum()),int((~observed).sum())]
    yh=np.array([fresh(R0,k,r,t,ps,z,mid,'future426') for z,t in enumerate(r['held'],24)])[:,idx];assert len(yh)==32 and max(R0[k,j][1] for t in r['held'] for j in t[2].values())<end
    bill.update(first_whole=b6[tar],second_whole=b7[tar],four_shadow=scost);rows.append(dict(i=i,k=k,w=w,u=u,id=r['rt'],stratum=sv,tie=bool(tie),q=v['q'],target=tar,ordinary_before=total,forecast=card,issue_line=a6,first_line=l6,second_line=l7,seal_line=lock,postcheck_line=mid,obs=[k6,e6,k7,e7],trigger=[int(x6[0]),int(x7[0])],decision=chosen,check_H=hh,shadow_counts=shadow_counts,halves=[int(yh[:16].sum()),int(yh[16:].sum())],step=[b6[tar],b7[tar]],step_shadow=scost))
    nct.update(primary=int(sv==1),secondary=int(sv==2),process_checks=4,held_pairs=32)
   nct.update(screen=len(pp))
 train=np.load(P26/'fit'/'training_ids.npz')['ids'];assert not ids.intersection(train);f=o/f'verified_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8') as out:out.write(encode_json(rows))
 return dict(i=i,counts=nct,physical=ph,cost=bill,allids=sorted(ids),range=[min(ids),max(ids)],n=len(rows),sha=sha(f),wall=time.monotonic()-tm)
def main():
 o=P26/'blind1';s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and s['fit']==sha(P26/'fit'/'model.json') and all(h==sha(P26/n) for n,h in s['code'].items())
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(observe,range(8)))
 ct=Counter();ph=Counter();cost=Counter();ids=set()
 for v,b in zip(e['workers'],rs):
  assert Counter(v['counts'])==Counter(b['counts']) and v['physical']==b['physical'];ct.update(b['counts']);ph.update(b['physical']);cost.update(b['cost']);ids.update(b.pop('allids'))
 dump(o/'audit.json',dict(complete=True,counts=ct,physical=ph,cost=cost,unique_ordinary_ids=len(ids),overlap_four_practice_archives=0,workers=rs,exit=sha(o/'exit.json'),settings=s['fit']));print(dict(ct),flush=True)
if __name__=='__main__':main()
