"""Reconstruct decisions, pre-action states and all four paired effects from the stored chronological field paths; never calls the simulator."""
from field436 import frozen,coin,DIAG,BR
from task436 import HOME,PRE,Path,rd,wr,dig,enc,ctx,ED,D,V,e,np,gzip,json,Counter
from audit435 import receipt as reconstruct
from concurrent.futures import ProcessPoolExecutor
def eq(a,b):
 if isinstance(a,dict):
  assert set(a)==set(b)
  for k in a:eq(a[k],b[k])
 elif isinstance(a,(list,float,np.ndarray)):np.testing.assert_allclose(a,b,rtol=3e-11,atol=3e-11)
 else:assert a==b
def rec(w,n,p):return dict(w=w.tolist(),n=n.tolist(),p=p.tolist())
def worker(i):
 f=HOME/'field';ex=rd(f/f'exit_{i}.json');p=f/f'run_{i}.jsonl.gz';assert dig(p)==ex['sha'];model,kap,cal=frozen();rows=[];hsteps=0
 with gzip.open(p,'rb') as ff:
  st=iter(map(json.loads,ff))
  def tag(t):
   ty,a=next(st);assert t==ty,(t,ty);return a
  assert tag('weights')==[cal['weights'],cal['selected']]
  for t,zb in st:
   assert t=='scene_and_ties';q=zb['meta'];r=q['r'];g=q['g'];assert not q['original']['bit']&g and q['tied'] and r[0][0]<r[1][0]
   for j,raw in enumerate(zb['ties']):
    assert raw['t']==j;_,cs,_=reconstruct(raw,r,g);assert V[cs[3]]==0 and q['ties'][j]==[raw['ctrl']['0']['bit'],raw['ctrl']['3']['bit'],raw['ref']['bit']]
   x=e.packx(q['original'],r,g,q['ties']);np.testing.assert_array_equal(x,q['x']);w,plan=model.start(x);eq(plan,tag('choose_intervention_before_scouts'));d=plan['d'];a,b=ED[d];lo=tag('five_lower_scouts');assert lo['low']==a and len(lo['records'])==5;S=np.array([ctx(v,r,d) for v in lo['records']],'f2').astype('f8');qa,L,(ha,hr)=model.ask(w,d,S,coin(q));recorded=tag('hypotheses_sealed_before_any_upper');ss=recorded.pop('scouts');eq(S,ss);eq(qa,recorded);ds=qa['chosen']['pair'];du=qa['random']['pair']
   raw=tag('actual_local_feedback');zz={int(k):v for k,v in raw['z'].items()};want=sorted(set(ds+du));assert sorted(zz)==want and [j['t'] for j in raw['raw']]==[8+t for t in want];cost={};failure={}
   for ix,cr in zip(want,raw['raw']):
    assert cr['ctrl'][str(a)]==lo['records'][ix] and set(cr['ctrl'])=={str(a),str(b)}
    z,_,_=reconstruct(cr,r,g);assert z[d]==zz[ix];cost[ix]=len(cr['ctrl'][str(b)]['tr'])+cr['ref']['steps'];failure[ix]=int(not cr['ctrl'][str(b)]['bit']&g)
   basepaid=sum(len(k['tr']) for k in lo['records']);basefail=sum(not (k['bit']&g) for k in lo['records']);price={};states={}
   for nm in DIAG:
    pair=du if nm=='random' else ds;wa=model.read(w,d,pair,zz,L,S,nm);kk=np.inf if nm=='type_only' else kap;states[nm]=(wa,model.store(),kk);price[nm]=[basepaid+sum(cost[t] for t in pair),basefail+sum(failure[t] for t in pair),7]
   wa=w.copy();nn=model.store();tot=0;price['ordinary']=[0,0,0];price['repeat']=[0,0,0]
   for t in (13,14,15):
    v=model.nom(wa,nn,kap);assert tag('ordinary_nom_before_receipt')==[t,v,3];cr,rr=tag('ordinary_paid');assert cr['t']==t and set(cr['ctrl'])==set(map(str,[0,v,3]));rr={int(k):z for k,z in rr.items()};_,c,pr=reconstruct(cr,r,g);assert rr=={p:c[p] for p in {v,3}};wa,nn=model.practice(wa,nn,kap,v,c[v]);tot+=V[c[3]]
    for nm,b0 in [('ordinary',v),('repeat',3)]:
     price[nm][0]+=pr((0,b0));price[nm][1]+=sum(not (cr['ctrl'][str(k)]['bit']&g) for k in (0,b0));price[nm][2]+=2
   states['ordinary']=(wa,nn,kap);pros,plain=tag('nominated_wholes_before_check');assert set(pros)==set(BR) and plain==tot
   for nm,(wa,nn,kk) in states.items():eq(pros[nm],dict(v=model.nom(wa,nn,kk),after=rec(wa,nn,model.forecast(wa,nn,kk))))
   assert pros['repeat']==dict(v=3,after=None) and pros['type_only']['v']==pros['active']['v']
   cr,cc=tag('actual_whole_test');cc={int(k):v for k,v in cc.items()};assert cr['t']==16 and set(cc)=={s['v'] for s in pros.values()} and set(cr['ctrl'])==set(map(str,set(cc)|{0}));_,cf,pc=reconstruct(cr,r,g);assert cc==cf;locks=tag('locked_before_independent_trials')
   for nm in BR:
    v=pros[nm]['v'];paid=[price[nm][0],pc((0,v))];failed=price[nm][1]+sum(not cr['ctrl'][str(j)]['bit']&g for j in (0,v))
    if nm=='repeat':end=None;act=3 if tot+V[cf[3]]>0 else 0
    else:
     wa,nn,kk=states[nm];wa,nn=model.practice(wa,nn,kk,v,cf[v]);end=rec(wa,nn,model.forecast(wa,nn,kk));act=model.choose(wa,nn,kk,v)
    eq(locks[nm],dict(act=act,after=end,price=paid,failed=failed,played=price[nm][2]+2))
   Z=[];C=[];HS=[]
   for t in range(40,88):
    cr,z,c=tag('independent');assert cr['t']==t and set(cr['ctrl'])=={'0','1','2','3'};zy,cy,cp=reconstruct(cr,r,g);assert z==[zy[i] for i in range(4)] and c==[cy[i] for i in (1,2,3)];Z.append(z);C.append(c);hsteps+=cp(range(4));HS.append(ctx(cr['ctrl'][str(a)],r,d).astype('f2').astype('f8').tolist())
   assert tag('end')==q['root'];rows.append(dict(root=q['root'],source=[q['i'],q['k'],q['w'],q['h']],rules=r,g=g,d=d,S=S.tolist(),prior=w.tolist(),qa=qa,zz=zz,scope=ha.tolist(),random_scope=hr.tolist(),pros=pros,check=cc,locks=locks,Z=Z,C=C,HS=HS))
 assert len(rows)==ex['counts']['enrolled'];out=f/f'verified_{i}.json.gz'
 with gzip.open(out,'xt',encoding='utf8',compresslevel=1) as fp:fp.write(enc(rows))
 res=dict(i=i,n=len(rows),sha=dig(out),held_steps=hsteps);wr(f/f'audit_part_{i}.json',res);return res
def aggregate(rr):
 f=HOME/'field';roots=set()
 for r in rr:
  p=f/f"verified_{r['i']}.json.gz";assert dig(p)==r['sha']
  with gzip.open(p,'rb') as fp:roots.update(z['root'] for z in json.load(fp))
 with np.load(HOME/'fit'/'split.npz') as v:groups=[set(v[k].tolist()) for k in ('train','dev','cal')]
 assert all(not (a&b) for i,a in enumerate(groups+[roots]) for b in (groups+[roots])[:i])
 wr(f/'audit.json',dict(complete=True,workers=rr,field_roots=len(roots),split_sizes=list(map(len,groups)),overlap=0,code=dig(Path(__file__))))
if __name__=='__main__':
 assert rd(HOME/'field'/'done.json')['complete']
 with ProcessPoolExecutor(8) as pp:rr=list(pp.map(worker,range(8)))
 aggregate(rr)

