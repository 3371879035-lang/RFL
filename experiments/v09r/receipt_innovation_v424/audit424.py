from exam424 import *
from read419 import opening,verify_trip,fresh
def worker(arg):
 i,o,wire=arg;N=base_net();M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);eq=loadall();B=eq[0];ct=Counter();ph=Counter();cc=Counter();rr=[];ids=set()
 for w in range(1 if wire else 12):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';raw,ms,d,gr,cs,n,phy,cost=opening(fo,i,k,w,wire,'blind',N,M);ids.update(r['rt'] for r in d['rows'].values());ct.update(n);ph.update(phy);cc.update(cost);pp=public_batch(cs,gr,M,C,R,ws,B);by=lambda key:next((ix,e[1]) for ix,e in ms if e[0]==key);ti,tickets=by('first424');pl,cards=by('pred424');sl,aa=by('kept424');end,nf=by('end424');ii={e[1]:(ix,e[2]) for ix,e in ms if e[0]=='observed4'};vv={e[1]:(ix,e[2],e[3]) for ix,e in ms if e[0]=='observed5'}
   assert by('fund19')[0]<ti<pl<sl<end and nf==len(pp) and set(pp)==set(cards)==set(aa)==set(vv)==set(ii)=={u for u,z in d['rows'].items() if 'verify424' in z or 'future424' in z} and tickets=={u:p['J'] for u,p in pp.items()}
   for u,p in pp.items():
    c=cs[u];r=d['rows'][u];s=p['s'];ta=c['tar'];a=ta[p['J']];R0=raw[int(u.split(':')[0])];il,tok=ii[u];t=r['incident424'];B4=verify_trip(R0,k,r,t,c['ps'],4,ti,il,'incident424');assert il<pl and set(B4)=={a} and tok==token(t,a);fc=card(eq,p,tok,process(t,a),c['inc']);saved=cards[u]
    for nm in ('first','J','j','q','base','inc','cond','oldcond','route'): assert fc[nm]==saved[nm]
    for nm in ('m','p','hs'):np.testing.assert_allclose(fc[nm],saved[nm],rtol=2e-6,atol=5e-8)
    for nm in fc['V']:np.testing.assert_allclose(fc['V'][nm],saved['V'][nm],rtol=2e-6,atol=5e-8)
    q=fc['q'];a=ta[s if not q else 1-s];li,obs,acts=vv[u];v=r['verify424'];bill=verify_trip(R0,k,r,v,c['ps'],5,pl,li,'verify424');assert set(bill)=={a} and li<sl and tuple(obs)==receipt(fc,v,a,B) and acts==aa[u]==read_receipt(fc,obs) and all(at in {-1,fc['base'],q} for at in acts.values());tkn,b,bo=obs
    assert np.asarray(saved['p'])[b,tkn]>0 and r['failed'] and len(r['future424'])==32
    yf=np.asarray([fresh(R0,k,r,z,c['ps'],time0,sl,'held424') for time0,z in enumerate(r['future424'],24)])[:,[s,1-s]];assert max(R0[k,a][1] for z in r['future424'] for a in z[2].values())<end
    rt={nm:np.asarray(tab)[bo if nm in ('frozen','matched') else b,tkn].tolist() for nm,tab in saved['V'].items()};P=np.asarray(saved['p']);vF=np.asarray(saved['V']['full']);m0=np.asarray(fc['m']);legal=sorted(set([-1,q,fc['base']]));vv0=np.concatenate((np.zeros((2,8,1)),vF),-1)[:,:,[j+1 for j in legal]];voi=float((P*vv0.max(-1)).sum()-np.r_[0,m0][np.array(legal)+1].max());rr.append(dict(i=i,w=w,k=k,u=u,id=r['rt'],inc=c['inc'],base=fc['base'],q=q,fold_half=[yf[:16].sum(0).tolist(),yf[16:].sum(0).tolist()],actions=acts,obs=obs,cond=fc['cond'],oldcond=fc['oldcond'],hs=fc['hs'],m=fc['m'],pred=rt,pr=float(P[b,tkn]),exp_voi=voi,coherence=fc['coherence'],step=bill[a],step4=B4[ta[p['J']]]))
   ct.update(incident=len(pp),verification=len(pp),held_alternatives=64*len(pp))
 for src in (V21/'practice1',P22/'practice1',P23/'practice1'):
  for f in src.glob('data_*.npz'):
   with np.load(f) as z:assert not ids.intersection(z['id'])
 f=o/'stored'/f'{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf-8',compresslevel=2) as g:g.write(encode_json(rr))
 return dict(i=i,counts=ct,physical=ph,common_cost=cc,n=len(rr),range=[min(ids),max(ids)],sha=sha(f))
if __name__=='__main__':
 o=P24/sys.argv[1];s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and s['fit']==sha(P24/'fit2'/'exit.json') and all(sha(P24/n)==h for n,h in s['versions'].items());(o/'stored').mkdir()
 with ProcessPoolExecutor(len(s['ids'])) as ex:rs=list(ex.map(worker,[(i,o,s['wire']) for i in s['ids']]))
 for a,b in zip(e['workers'],rs):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(o/'audit.json',dict(complete=True,workers=rs,exit=sha(o/'exit.json'),source=sha(P24/'audit424.py')));print([(r['i'],r['n']) for r in rs],flush=True)
