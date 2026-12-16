from baseb import *
def wave(E,z,L,old,md,head,M,beta,rg,pr,wire):
 rows=[];jobs=[];cnt=Counter()
 for n,hh in enumerate(rg.permutation(np.flatnonzero(z['reach']))[:(6 if wire else 32)]):
  r,pack=ordinary(E,L,z,int(hh),old,rg);rows.append(r);cnt.update(ordinary=1,failed=r['failed'])
  if pack is None:continue
  j=Job(E,r,pack,md);q=j.q;h=r['h'];E.stage='issue_first';E.log('first414',h,q);E.stage='first';f=j.tour(0,[q]);oq=f['y'][q];uq=oq[1];s=int(j.ct.first(oq)[0]);ctx,X=encode(j.tr,r['g'],j.opts,j.ps);pi,law=M.law(ctx,X);w=observe(pi,law,q,symbol(oq));z0=plan(law,w,q,uq);a=z0['a'];pre=int(z0['fixed'][a]);draw=int(pr.integers(2));A={name:s if name=='v411' else a for name in AR}
  E.stage='before_second';E.log('nominate414',h,A,pre,z0['branch'][a].tolist(),draw);E.stage='second';two=j.tour(1,A.values());oa=two['y'][a];direct,raw,fix,gen,corrected=choose(beta,X,law,w,z0,a,q,uq,symbol(oa));base=Question(j.ct,oq,two['y'][s]);legacy=int(base.pick(base.score(head,'full')))
  B=dict(direct=direct,model=raw,fixed=fix,coin=raw if draw else fix,v411=legacy)
  E.stage='before_third';E.log('respond414',h,B,gen,corrected);E.stage='third';three=j.tour(2,B.values());keep={arm:int(samekeep(q,uq,A[arm],two['y'][A[arm]][1],B[arm],three['y'][B[arm]][1])) for arm in AR}
  E.stage='policy_lock';E.log('lock414',h,keep);r.update(q=q,first_test=f,A=A,second=two,B=B,third=three,lock=keep,pred=[gen,corrected],routes=z0['branch'][a].tolist(),pre=pre,coin=draw);jobs.append((r,j));cnt.update(eligible=1)
 E.stage='sealed';E.log('endwave414',-1,[[r['h'],r['lock']] for r,j in jobs]);E.stage='held'
 for r,j in jobs:
  menu=sorted({r['q'],*r['A'].values(),*r['B'].values()});r['held']=[j.tour(t,menu) for t in range(4,12)]
 return rows,cnt
def worker(v):
 i,out,wire=v;c,S,lib,ip,e,l,md,head,L,old=newworld(i,out,wire);M=Actor(H/'fit1'/'response_profiles.npz');bt=np.load(P/'fit1'/'credit.npy');ct=Counter();pc=Counter();start=time.monotonic()
 for w in range(1 if wire else 3):
  Z,_,dp,aa,bb=S.panel('blind',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=Board(S,c,k,z,ref,'blind',w,e[k],l[k],f);rg=np.random.default_rng(seed(i,k,w,wire,'blind',730941));pr=np.random.default_rng(seed(i,k,w,wire,'blind',247707))
    rows,cnt=wave(E,z,L[k],old[k],md[k],head,M,bt,rg,pr,wire);dump(dp/(k+'_cases.json'),rows);ct.update(cnt);pc.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb))
 return dict(i=i,counts=ct,physical=pc,seconds=time.monotonic()-start)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=P/('wire1' if wire else 'blind1');f=P/'fit1'/'credit.npy';assert read(f.parent/'exit.json')['sha']==sha(f)
 if not wire:assert read(P/'wire1'/'audit_and_metrics.json')['complete']
 ids=[0] if wire else list(range(8));begin(out);start=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,base=sha(H/'fit1'/'response_profiles.npz'),head=sha(f),sources={k:sha(P/k) for k in ('PROTOCOL.md','fitb.py','baseb.py','runb.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rows=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,seconds=time.monotonic()-start,workers=rows));print([(x['i'],x['counts']) for x in rows])

