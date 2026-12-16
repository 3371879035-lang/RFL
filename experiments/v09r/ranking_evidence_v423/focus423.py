from exam423 import *
from read419 import opening,verify_trip,fresh
def setup(i,o):
 c=read(ev.S4/'run1'/'start.json')['cfg'];c['starts'].update(practice=681142300000,blind=682142300000);c['seed']=42399917;S,lb,ip,e,l=ev.sameC((c,o/'capture'),i,None);md,_=front(i);return c,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def sealed(c):
 q=c['q'];legal=np.array(sorted({-1,q,c['base']}));u0=np.asarray(c['old_u']);u=np.asarray(c['u']);po=np.asarray(c['old_mu'])[q];pn=np.asarray(c['mu'])[q];T=np.empty((2,2,5,4),int)
 def choose(a):return int(legal[np.r_[0.,a][legal+1].argmax()])
 for b in (0,1):
  for a in (0,1):
   for v in range(5):T[b,a,v]=[choose(po[a,v]),choose(u0+(pn[b,v]-u)),choose(u+(po[a,v]-u0)),choose(pn[b,v])]
 assert np.array_equal(T[:,0,:,3],np.asarray(c['arms']['new'][1])) and np.array_equal(T[0,:,:,0],np.asarray(c['arms']['newq_old'][1]))
 return dict(q=q,j=c['j'],J=c['J'],first=c['first'],base=c['base'],ru=c['rule'][q],ro=c['oldrule'],tab=T.tolist(),prior=[choose(u0),choose(u)],rare=max(c['hv'],c['lv'])<=.05,locked=c['oldlocks'][0]!=-9 and c['oldlocks'][0]==c['oldlocks'][1])
def see(ft,z,tr,B):
 x=features(process(z,tr),B.features,B.cuts);b=int(apply(x,ft['ru']));a=int(apply(x,ft['ro']));v=int(D[token(z,tr)]);return [b,a,v],ft['tab'][b][a][v]
def worker(args):
 i,o=args;st=setup(i,o);N=base_net();M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);B,Y,mm,ow=equip(False);ct=Counter();ph=Counter()
 for w in range(3):
  panels=panels19(st,w,'blind')
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as g:
    rows,cs,boards,count,gr=common19(st,panels,k,i,w,False,'blind',g,N,M);ct.update(count);pp=public_batch(cs,gr,M,C,R,ws,B);cards={};acts={};obs_marker(g,'first23f',{u:p['J'] for u,p in pp.items()})
    for u,p in pp.items():
     c=cs[u];a=c['tar'][p['J']];j=c['job'];j.E.stage='incident23f';t=actual(j,4,[a]);rows[u]['incident23f']=t;tok=token(t,a);obs_marker(g,'inc23f',u,tok);cards[u]=sealed(card(B,Y,p,tok,process(t,a),c['inc'],mm,ow,0))
    obs_marker(g,'pred23f',cards)
    for u,fc in cards.items():
     c=cs[u];j=c['job'];a=c['tar'][fc['first'] if not fc['q'] else 1-fc['first']];j.E.stage='verify23f';t=actual(j,5,[a]);rows[u]['verify23f']=t;b,act=see(fc,t,a,B);acts[u]=act;obs_marker(g,'read23f',u,b,act)
    obs_marker(g,'seal23f',acts)
    for u in cards:
     c=cs[u];j=c['job'];j.E.stage='held23f';rows[u]['future23f']=[compact(actual(j,t,c['tar'])) for t in range(24,56)]
    obs_marker(g,'end23f',len(pp));dump(fo/'records.json',dict(rows=rows,funded=gr));ct.update(incident=len(pp),verification=len(pp),held=64*len(pp));[ph.update(E.ct) for E in boards]
 return dict(i=i,counts=ct,physical=ph)
def observe(args):
 i,o=args;N=base_net();M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);B,Y,mm,ow=equip(False);ct=Counter();ph=Counter();rr=[]
 for w in range(3):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';raw,ms,dd,gr,cs,n,phy,bill=opening(fo,i,k,w,False,'blind',N,M);ct.update(n);ph.update(phy);pp=public_batch(cs,gr,M,C,R,ws,B);by=lambda name:next((ix,e[1]) for ix,e in ms if e[0]==name);tl,tickets=by('first23f');pl,cards=by('pred23f');sl,aa=by('seal23f');end,nf=by('end23f');ii={e[1]:(ix,e[2]) for ix,e in ms if e[0]=='inc23f'};vl={e[1]:(ix,e[2],e[3]) for ix,e in ms if e[0]=='read23f'};assert nf==len(pp) and set(pp)==set(cards)==set(aa)==set(tickets) and by('fund19')[0]<tl<pl<sl<end
   for u,p in pp.items():
    c=cs[u];r=dd['rows'][u];s=c['s'];ta=c['tar'];j=ta[p['J']];R0=raw[int(u.split(':')[0])];il,tok=ii[u];t=r['incident23f'];E=verify_trip(R0,k,r,t,c['ps'],4,tl,il,'incident23f');assert il<pl and set(E)=={j} and tok==token(t,j) and tickets[u]==p['J'];ft=sealed(card(B,Y,p,tok,process(t,j),c['inc'],mm,ow,0));assert ft==cards[u];q=ft['q'];tr=ta[s if not q else 1-s];v=r['verify23f'];li,bits,acts=vl[u];paid=verify_trip(R0,k,r,v,c['ps'],5,pl,li,'verify23f');assert li<sl and set(paid)=={tr} and see(ft,v,tr,B)==(bits,acts) and acts==aa[u] and all(a in [-1,ft['base'],q] for a in acts)
    yy=np.asarray([fresh(R0,k,r,z,c['ps'],t,sl,'held23f') for t,z in enumerate(r['future23f'],24)])[:,[s,1-s]];assert len(yy)==32 and max(R0[k,a][1] for z in r['future23f'] for a in z[2].values())<end
    rr.append(dict(i=i,w=w,k=k,u=u,id=r['rt'],inc=c['inc'],base=ft['base'],rare=ft['rare'],locked=ft['locked'],q=q,prior=ft['prior'],acts=acts,step=paid[tr],Yhalf=np.stack((yy[:16].sum(0),yy[16:].sum(0))).tolist()))
   ct.update(incident=len(pp),verification=len(pp),held=64*len(pp))
 ids={r['id'] for r in rr}
 for x in [V21/'practice1',P22/'practice1',P23/'practice1']:
  for fn in x.glob('data_*.npz'):
   with np.load(fn) as d:assert not ids.intersection(d['id'])
 assert not any(r['range'][0]<=v<=r['range'][1] for v in ids for r in read(P23/'exam1'/'audit.json')['workers'])
 f=o/f'obs_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=2) as h:h.write(encode_json(rr))
 return dict(i=i,n=len(rr),counts=ct,physical=ph,sha=sha(f))
def results(rr):
 from report423 import gap
 if not rr:return {'n':0}
 U=np.column_stack((np.zeros(len(rr)),np.array([r['Yhalf'] for r in rr]).sum(1)/32));A=np.array([r['acts'] for r in rr]);ii=np.arange(len(rr));base=U[ii,1+np.array([r['base'] for r in rr])];Z=U[ii[:,None],A+1];H=np.concatenate((np.zeros((len(rr),2,1)),np.array([r['Yhalf'] for r in rr])/16),2);m={}
 for j,k in enumerate(['old','old_prior_new_delta','new_prior_old_delta','new']):
  m[k]=dict(vs_t4=float((Z[:,j]-base).mean()),new_vs_this=gap(Z[:,3]-Z[:,j]),vs_old=gap(Z[:,j]-Z[:,0]),adopt=int((A[:,j]>=0).sum()),half_vs_old=(H[ii,:,A[:,j]+1]-H[ii,:,A[:,0]+1]).mean(0).tolist())
 return dict(n=len(rr),steps=sum(x['step'] for x in rr),methods=m,unique_ids=len(set(r['id'] for r in rr)))
if __name__=='__main__':
 o=P23/'focus1'
 if sys.argv[1]=='run':
  begin(o);tm=time.monotonic();dump(o/'start.json',dict(source=sha(P23/'focus423.py'),origin=sha(P23/'exam1'/'audit.json'),study=sha(P23/'FOCUS.md'),fit=sha(P23/'fit1'/'exit.json'),oldfit=sha(P22/'fit1'/'exit.json'),strategy=sha(P23/'policy423.py'),ids=list(range(8))))
  with ProcessPoolExecutor(8) as ex:r=list(ex.map(worker,[(i,o) for i in range(8)]))
  dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-tm,workers=r));print([w['counts'] for w in r])
 else:
  s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and s['source']==sha(P23/'focus423.py') and s['fit']==sha(P23/'fit1'/'exit.json') and s['oldfit']==sha(P22/'fit1'/'exit.json') and s['strategy']==sha(P23/'policy423.py') and s['study']==sha(P23/'FOCUS.md')
  with ProcessPoolExecutor(8) as ex:r=list(ex.map(observe,[(i,o) for i in range(8)]))
  rr=[]
  for a,b in zip(e['workers'],r):
   assert a['counts']==b['counts'] and a['physical']==b['physical']
   with gzip.open(o/f"obs_{a['i']}.json.gz",'rt',encoding='utf8') as g:rr.extend(json.load(g))
  out={}
  for i,k in enumerate(('open','supported')):
   z=[r for r in rr if r['inc']==i];out[k]={'all':results(z),'rare':results([r for r in z if r['rare']]),'rare_old_locked':results([r for r in z if r['rare'] and r['locked']])}
  dump(o/'result.json',dict(complete=True,workers=r,result=out));print(out['open']['all'])
