from exam424 import *
from read419 import opening,verify_trip,fresh
def setupd(i,o):
 c=read(ev.S4/'run1'/'start.json')['cfg'];c['starts'].update(practice=741142400000,blind=743142400000);c['seed']=42497527;S,lib,ip,e,l=ev.sameC((c,o/'capture'),i,None);md,_=front(i)
 return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def initial(eqp,p,tok,x,inc):
 c=card(eqp,p,tok,x,inc);q=c['q'];cnt=p['cnt'].copy();cnt[p['j'],D[tok]]+=1;return dict(J=p['J'],first=p['s'],q=q,base=c['base'],rule=c['cond'],full=c['route']['full'],eight=c['route']['read8'],d0=np.asarray(c['V']['read8'])[:,:,q].tolist(),d1=np.asarray(c['V']['full'])[:,:,q].tolist(),sum_before=float(cnt[q]@np.arange(-2,3)),count_before=int(cnt[q].sum()))
def test5(c,t,g,B,fit):
 q=c['q'];k=token(t,g);ft=features(process(t,g),B.features,B.cuts);b=int(apply(ft,c['rule']));af=c['full'][b][k];ae=c['eight'][b][k];qual=({af,ae}=={-1,q});sig=float(DU[k]);z=dict(k=k,b=b,af=af,ae=ae,disagree=af!=ae,qual=qual)
 if not qual:return z
 a=fit['lambda_history']['value'];gain=fit['gamma_actual']['value'];u=c['d0'][b][k];v=c['d1'][b][k];m=u+a*(v-u);choose=lambda s:q if s>0 else -1;actions=[]
 for nz in (-2,-1,0,1,2):
  actions.append(dict(resolve=choose(m+gain*(nz-m)),masked=choose(m),full=af,eight=ae,empirical=choose(c['sum_before']+sig+nz),repeat_alone=choose(nz)))
 return dict(**z,m=m,d0=u,d1=v,actions=actions)
def work(arg):
 i,o=arg;st=setupd(i,o);N=base_net();M=oldactor(False);C=learned(False);R=loader(False);W=weights421(False);eq=loadall();fit=read(P24/'dispute_fit'/'model.json');B=eq[0];ct=Counter();ph=Counter()
 for w in range(20):
  pan=panels19(st,w,'blind')
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,boards,co,gr=common19(st,pan,k,i,w,False,'blind',f,N,M);ct.update(co);pp={u:p for u,p in public_batch(cs,gr,M,C,R,W,B).items() if cs[u]['inc']==0};obs_marker(f,'t4ask',{u:p['J'] for u,p in pp.items()});cards={};op={};acts={}
    for u,p in pp.items():
     c=cs[u];g=c['tar'][p['J']];j=c['job'];j.E.stage='incident424b';z=actual(j,4,[g]);rows[u]['incB']=z;tok=token(z,g);obs_marker(f,'t4seen',u,tok);cards[u]=initial(eq,p,tok,process(z,g),0)
    obs_marker(f,'t5tables',cards)
    for u,a in cards.items():
     c=cs[u];j=c['job'];g=c['tar'][a['first'] if a['q']==0 else 1-a['first']];j.E.stage='first424b';z=actual(j,5,[g]);rows[u]['firstB']=z;op[u]=test5(a,z,g,B,fit);obs_marker(f,'t5seen',u,op[u]['k'],op[u]['b'])
    obs_marker(f,'t6tables',op)
    for u,a in op.items():
     if not a['qual']:continue
     cv=cards[u];c=cs[u];j=c['job'];g=c['tar'][cv['first'] if not cv['q'] else 1-cv['first']];j.E.stage='resolve424b';z=actual(j,6,[g]);rows[u]['trialB']=z;nz=int(D[token(z,g)]);acts[u]=a['actions'][nz];obs_marker(f,'t6seen',u,nz,acts[u])
    obs_marker(f,'sealB',acts)
    for u in acts:
     c=cs[u];j=c['job'];j.E.stage='future424b';rows[u]['heldB']=[compact(actual(j,t,c['tar'])) for t in range(24,56)]
    obs_marker(f,'endB',len(acts));dump(fo/'records.json',dict(rows=rows,funded=gr));ct.update(first=len(pp),all_disputes=sum(a['disagree'] for a in op.values()),resolutions=len(acts),held_alternatives=64*len(acts));[ph.update(e.ct) for e in boards]
 return dict(i=i,counts=ct,physical=ph)
def observe(arg):
 i,o=arg;N=base_net();M=oldactor(False);C=learned(False);R=loader(False);W=weights421(False);eq=loadall();B=eq[0];fit=read(P24/'dispute_fit'/'model.json');ct=Counter();ph=Counter();bill5=0;rr=[];caseids=set()
 for w in range(20):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';raw,ms,d,gr,cs,n,phy,_=opening(fo,i,k,w,False,'blind',N,M);caseids.update(r['rt'] for r in d['rows'].values());ct.update(n);ph.update(phy);pp={u:p for u,p in public_batch(cs,gr,M,C,R,W,B).items() if cs[u]['inc']==0};by=lambda name:next((l,a[1]) for l,a in ms if a[0]==name);ti,iq=by('t4ask');l5,cards=by('t5tables');l6,dif=by('t6tables');sl,acts=by('sealB');le,nc=by('endB');ob=lambda key:{a[1]:(l,*a[2:]) for l,a in ms if a[0]==key};u4,u5,u6=map(ob,('t4seen','t5seen','t6seen'))
   assert by('fund19')[0]<ti<l5<l6<sl<le and set(iq)==set(pp)==set(dif)==set(cards)==set(u4)==set(u5) and set(acts)==set(u6)=={u for u,a in dif.items() if a['qual']}=={u for u,r in d['rows'].items() if 'heldB' in r or 'trialB' in r} and nc==len(acts)
   for u,p in pp.items():
    r=d['rows'][u];cs0=cs[u];R0=raw[int(u.split(':')[0])];ta=cs0['tar'];s=p['s'];g=ta[p['J']];t4=r['incB'];l4,tok=u4[u];bt=verify_trip(R0,k,r,t4,cs0['ps'],4,ti,l4,'incident424b');assert l4<l5 and set(bt)=={g} and iq[u]==p['J'] and tok==token(t4,g);sv=initial(eq,p,tok,process(t4,g),0);assert sv==cards[u];q=sv['q'];g=ta[s if not q else 1-s];t5=r['firstB'];la,v,b=u5[u];bt=verify_trip(R0,k,r,t5,cs0['ps'],5,l5,la,'first424b');assert la<l6 and set(bt)=={g};bill5+=bt[g];a=test5(sv,t5,g,B,fit);assert a==dif[u] and v==a['k'] and b==a['b']
    if not a['qual']:continue
    li,nz,re=u6[u];t6=r['trialB'];bx=verify_trip(R0,k,r,t6,cs0['ps'],6,l6,li,'resolve424b');assert li<sl and set(bx)=={g} and nz==D[token(t6,g)] and re==a['actions'][nz]==acts[u] and set(re.values())<={-1,q}
    yf=np.asarray([fresh(R0,k,r,ids,cs0['ps'],t,sl,'future424b') for t,ids in enumerate(r['heldB'],24)])[:,ta.index(g)];assert len(yf)==32 and max(R0[k,x][1] for z in r['heldB'] for x in z[2].values())<le
    rr.append(dict(i=i,k=k,w=w,u=u,id=r['rt'],q=q,rule=sv['rule'],first=int(DU[v]),repeat=nz-2,evidence=[a['d0'],a['d1'],a['m']],joined=a['m']+fit['gamma_actual']['value']*(nz-2-a['m']),kept=re,step5=bt[g],step6=bx[g],halves=[int(yf[:16].sum()),int(yf[16:].sum())]))
   ct.update(first=len(pp),all_disputes=sum(a['disagree'] for a in dif.values()),resolutions=len(acts),held_alternatives=64*len(acts))
 for src in (V21/'practice1',P22/'practice1',P23/'practice1'):
  for fn in src.glob('data_*.npz'):
   with np.load(fn) as z:assert not caseids.intersection(z['id'])
 assert not any(a['range'][0]<=x<=a['range'][1] for x in caseids for a in read(P24/'exam1'/'audit.json')['workers'])
 f=o/f'{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf-8') as g:g.write(encode_json(rr))
 return dict(i=i,n=len(rr),counts=ct,physical=ph,screen_step5=bill5,sha=sha(f))
def result(o,rs):
 R=[];ct=Counter();ph=Counter()
 for a in rs:
  f=o/f"{a['i']}.json.gz";assert sha(f)==a['sha'];ct.update(a['counts']);ph.update(a['physical'])
  with gzip.open(f,'rt',encoding='utf-8') as g:R.extend(json.load(g))
 n=len(R);hh=np.asarray([r['halves'] for r in R])/16;uu=hh.mean(1);ac={name:np.asarray([r['kept'][name]>=0 for r in R]) for name in ('resolve','masked','eight','full','empirical','repeat_alone')};s=np.array([r['i'] for r in R]);re=np.array([r['repeat'] for r in R]);tab={}
 for nm in ac:
  gain=(ac['resolve'].astype(int)-ac[nm].astype(int));d=gain*uu;tab[nm]=dict(retained=int(ac[nm].sum()),mean_over_unchanged=float((ac[nm]*uu).mean()),resolved_minus_this=float(d.mean()),changed=int((gain!=0).sum()),better=int((d>0).sum()),worse=int((d<0).sum()),equal=int((d==0).sum()),halves=(hh*gain[:,None]).mean(0).tolist(),by_source={str(i):float(d[s==i].mean()) for i in np.unique(s)})
 out=dict(complete=True,model=sha(P24/'dispute_fit'/'model.json'),exit=sha(o/'exit.json'),workers=rs,counts=ct,physical=ph,unique_resolved_ids=len(set(r['id'] for r in R)),all_screen_step5=sum(r['screen_step5'] for r in rs),step5_disputed=sum(r['step5'] for r in R),step6_disputed=sum(r['step6'] for r in R),second_observation_histogram={str(v):int((re==v).sum()) for v in range(-2,3)},policies=tab);dump(o/'result.json',out);print(ct,tab,flush=True)
if __name__=='__main__':
 o=P24/'dispute1'
 if sys.argv[1]=='run':
  begin(o);tm=time.monotonic();dump(o/'start.json',dict(model=sha(P24/'dispute_fit'/'model.json'),study=sha(P24/'DISPUTE.md'),code=sha(P24/'dispute424.py'),parent=sha(P24/'exam1'/'audit.json'),mainfit=sha(P24/'fit2'/'exit.json'),seed=42497527,origin=743142400000))
  with ProcessPoolExecutor(8) as ex:rr=list(ex.map(work,[(i,o) for i in range(8)]))
  dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-tm,workers=rr));print([r['counts'] for r in rr])
 else:
  st=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and st['code']==sha(P24/'dispute424.py') and st['study']==sha(P24/'DISPUTE.md') and st['model']==sha(P24/'dispute_fit'/'model.json')
  with ProcessPoolExecutor(8) as ex:rs=list(ex.map(observe,[(i,o) for i in range(8)]))
  for a,b in zip(e['workers'],rs):assert a['counts']==b['counts'] and a['physical']==b['physical']
  result(o,rs)
