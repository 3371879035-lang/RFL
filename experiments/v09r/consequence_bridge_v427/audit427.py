"""Stored-only audit; never calls the simulator. Derive receipts from underlying paired terminal events."""
from trial427 import *
from read419 import opening,verify_trip,fresh
from raw414 import steps
def endpoints(R,k,z,tar,g):
 b=R[k,z[0]][0][8];ref=R[k,z[1]][0][6][7];v=R[k,z[2][str(tar)]][0];e=v[11] if v[2]=='edit' else v[9];gg,d=splitutility(b,ref,e,g);y=uc(e,ref,g)-uc(b,ref,g)
 assert gg-d==y
 return np.array([y,gg,d,int(bool(e&1))-int(bool(b&1)),int(bool(e&2))-int(bool(b&2)),int(b),int(e)])
def cert8(R,k,r,z,tar,ps,lo,hi):
 b,lb=R[k,z[0]];ref,lr=R[k,z[1]];e,le=R[k,z[2][str(tar)]];assert lo<lb<lr<le<hi and b[1]==ref[1]==e[1]=='third_whole427' and b[4:6]==ref[4:6]==e[4:6]==[r['h'],8] and b[2]=='episode' and ref[2]=='ref' and b[6]==e[6] and list(z[2])==[str(tar)]
 law=[r['opts'][a] for a in ps[tar]];assert (e[2]=='edit' and law==[e[7:10]]) or (e[2]=='whole' and e[7]==law)
 c=endpoints(R,k,z,tar,r['g']);return paircode(c[5],c[6],c[0]),steps(b)+steps(ref)+steps(e)
def workaudit(i):
 o=P27/'blind1';N,M,C,R,W,eq,rf,mi=models();B=eq[0];bridge=Bridge(rf);alpha=read(P27/'fit'/'model.json')['alpha'];rows=[];ct=Counter();ph=Counter();bill=Counter();roots=set()
 for w in range(WINS):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';raw,marks,d,gr,cs,n,pb,pre=opening(fo,i,k,w,False,'blind',N,M);ct.update(n);ph.update(pb);bill.update(pre);roots.update(r['rt'] for r in d['rows'].values());pp={u:p for u,p in public_batch(cs,gr,M,C,R,W,B).items() if not cs[u]['inc']}
   one=lambda nm:next((l,a[1]) for l,a in marks if a[0]==nm);obs=lambda nm:{a[1]:(l,*a[2:]) for l,a in marks if a[0]==nm}
   l4,ask4=one('ticket427');l5,ask5=one('ask5');l6,s6=one('predict_before_both');l7,s7=one('ask7');l8,t8=one('predict_before_third');lock,ac=one('lock_before_any_verification');mid,ns=one('after_shadow');end,nt=one('end427');o4,o5,o6,o7,o8=[obs(nm) for nm in ('r4','r5','r6','r7','r8')]
   assert one('fund19')[0]<l4<l5<l6<l7<l8<lock<mid<end and set(ask4)==set(pp)==set(ask5)==set(o4)==set(o5) and set(s6)==set(s7)==set(o6)==set(o7)==set(ac) and set(o8)==set(t8) and ns==len(t8) and nt==len(s6)
   assert {u for u,r in d['rows'].items() if 'held' in r}==set(s6) and {u for u,r in d['rows'].items() if 'shadow' in r or 't8' in r}==set(t8)
   for u,p in pp.items():
    r=d['rows'][u];dd=cs[u];rg=raw[int(u.split(':')[0])];ps=dd['ps'];ta=dd['tar'];jj=ta[p['J']];t=r['t4'];a4,k4=o4[u];bt=verify_trip(rg,k,r,t,ps,4,l4,a4,'prefix4_427');assert a4<l5 and set(bt)=={jj} and ask4[u]==p['J'] and k4==token(t,jj);bill['prefix4']+=bt[jj];v=initial424(eq,p,k4,process(t,jj),0);assert ask5[u]==v
    q=v['q'];idx=p['s'] if not q else 1-p['s'];tar=ta[idx];a5,k5,bc=o5[u];t=r['t5'];bt=verify_trip(rg,k,r,t,ps,5,l5,a5,'prefix5_427');assert a5<l6 and set(bt)=={tar} and k5==token(t,tar);x5=process(t,tar);b=disposition(v,k5,x5,B);assert b['b']==bc;bill['prefix5']+=bt[tar];sv=choose_stratum(b,public_coin(i,w,k,u));ct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']));assert bool(sv)==(u in s6)
    if not sv:continue
    emb=emb1(B,dd);g=r['g'];c=forecast_seal(rf.issue(emb,p['j'],k4,q,k5,x5,b['m']),rf,mi);dm=bridge.issue(emb,g,p['j'],q,k4,k5,c);total=int(v['sum_before']+DU[k5]);s=s6[u];rule=rf.rules[c['rule']];assert s==dict(target=tar,stratum=sv,total=total,goal=g,process=c,bridge=dm,consequence_if_H=[concise(dm,phh,g) for phh in np.eye(3)]) and s7[u]==tar
    a6,k6,x6,fs=o6[u];t=r['t6'];bt=verify_trip(rg,k,r,t,ps,6,l6,a6,'first_whole427');assert a6<l7 and set(bt)=={tar} and k6==token(t,tar) and x6==int(event(process(t,tar),rule)) and fs==second_forecast(c,k6,x6);bill['test6']+=bt[tar]
    a7,k7,x7,old=o7[u];t=r['t7'];bt=verify_trip(rg,k,r,t,ps,7,l7,a7,'second_whole427');assert a7<l8 and set(bt)=={tar} and k7==token(t,tar) and x7==int(event(process(t,tar),rule)) and old==action(c,k6,x6,k7,x7,mi,total);bill['test7']+=bt[tar]
    tie=bool(DU[k6]==DU[k7]==0);assert tie==(u in t8);code=None;truth=None;ppublic=None;c0=None;cost8=0;aline=None
    if tie:
     p1=old['posterior'] if old['winner'] is not None else c['pr'];ppublic=t8[u];assert ppublic==concise(dm,p1,g);c0=concise(dm,c['pr'],g);aline,code=o8[u];assert aline<lock;real,cost8=cert8(rg,k,r,r['t8'],tar,ps,l8,aline);assert real==code;bill['third']+=cost8
     sh=[]
     for tnum,z in enumerate(r['shadow'],20):
      bt=verify_trip(rg,k,r,z,ps,tnum,lock,mid,'shadow427');assert set(bt)=={tar};sh.append(process(z,tar));bill['post_shadow']+=bt[tar]
     assert len(sh)==4;truth=int(fingerprint(np.array(sh),rule))
    a=decide(c,dm,old,k6,k7,code,mi,alpha);assert ac[u]==a
    held=[]
    for it,zz in enumerate(r['held'],24):
     y=fresh(rg,k,r,zz,ps,it,mid,'future427');out=endpoints(rg,k,zz,tar,g);assert int(out[0])==y[idx] and max(rg[k,sid][1] for sid in zz[2].values())<end;held.append(out)
     bill['post_held']+=sum(steps(rg[k,sid][0]) for sid in (zz[0],zz[1],*zz[2].values()))
    assert len(held)==32;he=np.array(held);hh=np.array([he[:16,:5].sum(0),he[16:,:5].sum(0)])
    if tie:
     for fc in (ppublic,c0):
      ks=np.array(fc['prior_K']);pz=np.array(fc['witness_by_K']);assert np.allclose(pz.sum(1),1) and np.allclose(ks.sum(),1)
     ks=np.array(ppublic['prior_K']);pz=np.array(ppublic['witness_by_K']);z=code//16;l=pz[:,code];ls=pz[:,16*z:16*z+16].sum(1);assert np.allclose(norm(ks*l),a['bridge']['after_facts']) and np.allclose(norm(ks*ls),a['bridge']['after_score'])
    rows.append(dict(i=i,k=k,w=w,u=u,root=r['rt'],goal=g,q=q,target=tar,stratum=sv,tie=tie,pattern=c['wording'],rule=c['rule'],observed=[k6,x6,k7,x7],process_status=old['status'],H=old['winner'],verified_H=truth,pre3keep=old['keep'],pre3value=old['full'],prospect=ppublic,masked_prospect=c0,decision=a,actual_sums=hh.tolist(),short_cost=cost8,lines=[l6,a6,l7,a7,l8,aline,lock,mid,end]))
    ct.update(primary=int(sv==1),secondary=int(sv==2),third=int(tie),shadow=4*int(tie),held=32)
   ct.update(screen=len(pp))
 train=np.load(P26/'fit'/'training_ids.npz')['ids'];assert len(set(train).intersection(roots))==0
 oldstart=read(P26/'blind1'/'audit.json');assert all(max(v['range'])<min(roots) or min(v['range'])>max(roots) for v in oldstart['workers'])
 f=o/f'verified_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8') as g:g.write(encode_json(rows))
 return dict(i=i,n=len(rows),counts=ct,physical=ph,bill=bill,roots=sorted(roots),sha=sha(f))
if __name__=='__main__':
 o=P27/'blind1';s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and all(sha(P27/n)==h for n,h in s['code'].items()) and s['bridge_model']==sha(P27/'fit'/'model.json') and s['process_model']==sha(P26/'fit'/'model.json')
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(workaudit,range(8)))
 roots=set();ct=Counter();ph=Counter();bill=Counter()
 for a,b in zip(rs,e['workers']):
  assert a['i']==b['i'] and Counter(a['counts'])==Counter(b['counts']) and a['physical']==b['physical'];roots.update(a.pop('roots'));ct.update(a['counts']);ph.update(a['physical']);bill.update(a['bill'])
 assert sum(bill.values())==ph['steps']
 dump(o/'audit.json',dict(complete=True,root_count=len(roots),overlap_old_practice_and_prior_blind=0,counts=ct,physical=ph,bill=bill,workers=rs,native_exit=sha(o/'exit.json'),auditor=sha(P27/'audit427.py')));print(dict(ct),flush=True)
