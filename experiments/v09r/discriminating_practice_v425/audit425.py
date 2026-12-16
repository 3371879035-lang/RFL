from exam425 import *
def audit_one(arg):
 i,o,wire=arg;N,M,C,R,W,eq,rd,mi=setup(wire);B=eq[0];ct=Counter();ph=Counter();rr=[];idset=set();bill=Counter()
 for w in range(1 if wire else 32):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';raw,ms,doc,gr,cs,n,phy,prefix=opening(fo,i,k,w,wire,'blind',N,M);bill.update(prefix);ct.update(n);ph.update(phy);idset.update(r['rt'] for r in doc['rows'].values())
   by=lambda s:next((l,a[1]) for l,a in ms if a[0]==s);ob=lambda s:{a[1]:(l,*a[2:]) for l,a in ms if a[0]==s};pp={u:p for u,p in public_batch(cs,gr,M,C,R,W,B).items() if not cs[u]['inc']};a4,ids4=by('ask4');a5,v4=by('ask5');a6,s6=by('ask6');a7,tg=by('ask7');ls,locks=by('seal425');le,num=by('end425');z4,z5,z6,z7=[ob(s) for s in ['seen4','seen5','seen6','seen7']];assert by('fund19')[0]<a4<a5<a6<a7<ls<le and set(pp)==set(ids4)==set(v4)==set(z4)==set(z5) and set(tg)==set(locks)==set(s6)==set(z6)==set(z7) and len(tg)==num
   assert set(tg)=={u for u,r in doc['rows'].items() if ('t6'in r or 't7'in r or 'held425'in r)}
   for u,p in pp.items():
    r=doc['rows'][u];d=cs[u];R0=raw[int(u.split(':')[0])];tt=d['tar'];g=tt[p['J']];l4,t4=z4[u];t=r['t4'];bt=verify_trip(R0,k,r,t,d['ps'],4,a4,l4,'initial425');assert set(bt)=={g} and l4<a5 and token(t,g)==t4 and ids4[u]==p['J'];bill['t4']+=bt[g];v=initial424(eq,p,t4,process(t,g),0);assert v==v4[u]
    q=v['q'];index=p['s'] if not q else 1-p['s'];ta=[tt[index],tt[1-index]];l5,k5,b5=z5[u];t=r['t5'];bt=verify_trip(R0,k,r,t,d['ps'],5,a5,l5,'target425');assert set(bt)=={ta[0]} and l5<a6;bill['t5']+=bt[ta[0]];b=disposition(v,token(t,ta[0]),process(t,ta[0]),B);assert b['k']==k5 and b['b']==b5;ct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']));sv=choose_stratum(b,public_coin(i,w,k,u));assert (u in locks)==bool(sv)
    if not sv:continue
    c=rd.prepare(embed1(B,d),p['j'],int(t4),q,int(k5),b['m']);coin=public_coin(i,w,k,u,55)%2;assert s6[u]==[sv,coin,emboss(c)] and tg[u]==ta[0];l6,sc=z6[u];a=r['t6'];bt=verify_trip(R0,k,r,a,d['ps'],6,a6,l6,'question425');assert set(bt)==set(ta) and l6<a7;cost6=[bt[g] for g in ta];o6=[token(a,g) for g in ta];x6=[process(a,g) for g in ta];assert sc==observe6(rd,c,o6,x6,mi['weights'],mi['kappa'])
    l7,e7=z7[u];t=r['t7'];bt=verify_trip(R0,k,r,t,d['ps'],7,a7,l7,'whole425');assert set(bt)=={ta[0]} and l7<ls;k7=token(t,ta[0]);qq=c['ask'];decision=retained(rd,c,o6,x6,k7,process(t,ta[0]),mi['weights'],mi['kappa'],coin,v['sum_before']+DU[k5],b['af'],b['ae']);assert decision==locks[u] and decision['e7']==e7 and decision['e6']==[sx[0] for sx in sc];yf=np.array([fresh(R0,k,r,hh,d['ps'],j,ls,'future425') for j,hh in enumerate(r['held425'],24)])[:,index];assert len(yf)==32 and max(R0[k,z][1] for h in r['held425'] for z in h[2].values())<le
    rr.append(dict(i=i,w=w,k=k,u=u,id=r['rt'],stratum=sv,coin=coin,q=q,asked=qq,v4=t4,v5=k5,v6=o6,v7=k7,m=c['m'],ok=c['arms'][qq]['ok'],feature=rd.rules[c['arms'][qq]['r']]['name'],pre6=sc[qq][1],seal=s6[u][2],step6=cost6,step7=bt[ta[0]],signed6=int(DU[o6[qq]]),sig7=int(DU[k7]),halves=[int(yf[:16].sum()),int(yf[16:].sum())],**decision))
    ct.update(primary=sv==1,secondary=sv==2,held_pairs=32)
   ct.update(screen=len(pp))
 f=o/f'cases_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8') as h:h.write(encode_json(rr))
 return dict(i=i,counts=ct,physical=ph,screen_cost=bill,n=len(rr),sha=sha(f),all_ids=sorted(idset))
def compare(R,name,ref='active'):
 a=np.array([r['keep'][ref]-r['keep'][name] for r in R]);h=np.asarray([r['halves'] for r in R])/16;y=h.mean(1);d=a*y;ix=np.array([r['i'] for r in R]);traj={}
 for s in np.unique(ix):traj[str(s)]=dict(n=int((ix==s).sum()),difference=float(d[ix==s].mean()))
 return dict(retained=sum(r['keep'][name] for r in R),utility=float(np.mean([r['keep'][name]*v for r,v in zip(R,y)])),difference=float(d.mean()),change=int((a!=0).sum()),better=int((d>0).sum()),worse=int((d<0).sum()),tied_change=int(((d==0)&(a!=0)).sum()),halves=(a[:,None]*h).mean(0).tolist(),by_source=traj)
def metrics(R):
 if not R:return dict(n=0)
 n=len(R);h=np.array([r['halves'] for r in R])/16;y=h.mean(1);ac=list(R[0]['keep']);a=np.array([r['value']['active'] for r in R]);masked=np.array([r['value']['masked'] for r in R]);sel=np.array([r['asked'] for r in R]);zero=np.array([r['signed6']==0 for r in R]);st={}
 for j in ac:
  if j not in R[0]['questions']:continue
  st[j]=sum(r['step6'][r['questions'][j]]+(0 if j=='oldB_one' else r['step7']) for r in R)
 def differences(sample):
  return {j:compare(sample,j) for j in ('masked','typed6','signed6','terminal','direct_same','direct_repeat','repeat','alternative','uniform')} if sample else {}
 ids,inv,ct=np.unique([r['id'] for r in R],return_inverse=True,return_counts=True);weights=1/ct[inv];active=np.array([r['keep']['active'] for r in R]);eqroot={j:float(np.average((active-[r['keep'][j] for r in R])*y,weights=weights)) for j in ('repeat','alternative','uniform','masked','direct_repeat','ordinary_repeat')}
 mse={j:float(np.mean((np.array([r['value'][j] for r in R])-y)**2)) for j in R[0]['value'] if not j.startswith('ordinary')}
 return dict(n=n,unique_roots=len(ids),other=int(sel.sum()),certified=sum(r['ok'] for r in R),costs_in_environment_steps_including_whole7=st,target_7_steps=sum(r['step7'] for r in R),neutral6=int(zero.sum()),neutral7=sum(r['sig7']==0 for r in R),other_probe_details=differences([r for r in R if r['asked']]),candidate_hist=dict(Counter(r['feature'] for r in R if r['ok'])),neutral6_details=differences([r for r in R if r['signed6']==0]),neutral6_up=int(((a-masked>1e-12)&zero).sum()),neutral6_down=int(((a-masked < -1e-12)&zero).sum()),neutral6_identical=int(((np.abs(a-masked)<=1e-12)&zero).sum()),pred_mse=mse,root_balanced_differences=eqroot,controls={j:compare(R,j) for j in ac},v7_changes_vs_provisional=compare(R,'early'),future_positive=int((y>0).sum()),future_negative=int((y<0).sum()),future_zero=int((y==0).sum()))
def run(wire):
 o=P25/('wire1' if wire else 'blind1');s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and all(sha(P25/n)==h for n,h in s['versions'].items()) and (wire or s['fit']==sha(P25/'fit1'/'model.json'))
 with ProcessPoolExecutor(len(s['ids'])) as ex:re=list(ex.map(audit_one,[(i,o,wire) for i in s['ids']]))
 rows=[];ct=Counter();phy=Counter();ids=set();cost=Counter()
 for a,b in zip(e['workers'],re):
  assert Counter(a['counts'])==Counter(b['counts']) and a['physical']==b['physical'];ct.update(b['counts']);phy.update(b['physical']);cost.update(b['screen_cost']);ids.update(b.pop('all_ids'));f=o/f"cases_{b['i']}.json.gz";assert sha(f)==b['sha']
  with gzip.open(f,'rt',encoding='utf8') as h:rows.extend(json.load(h))
 if not wire:
  for d in (V21/'practice1',P22/'practice1',P25/'practice1'):
   for i in range(8):
    with np.load(d/f'data_{i}.npz') as z:assert not ids.intersection(z['id'])
  assert not ids.intersection(read(P25/'wire1'/'wire_ids.json'))
 else:dump(o/'wire_ids.json',sorted(ids))
 dump(o/'audit.json',dict(complete=True,wire=wire,exit_sha=sha(o/'exit.json'),model_sha=s['fit'],library=s['lib'],workers=re,counts=ct,physical=phy,screen_environment_steps=cost,all_unique_roots=len(ids),no_training_id_overlap=not wire,primary=metrics([r for r in rows if r['stratum']==1]),secondary=metrics([r for r in rows if r['stratum']==2])));print(dict(ct),flush=True)
if __name__=='__main__':run(sys.argv[1]=='wire')
