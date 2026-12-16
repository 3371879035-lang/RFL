from shared415 import *
from actor415 import InquiryNet,pairchoice
sys.path.insert(0,str(OLD/'practice_value_b'));from baseb import choose as choose414
AR=('read','book','coin','short','sbook','oldprobe','obook','v414b','v411')
def fixed_a(p,v,a):
 m=len(p);u,t=np.triu_indices(m,1);sc=(np.maximum(v[a,u],v[a,t])*p[a]).sum(1);ix=int(sc.argmax());b,c=int(u[ix]),int(t[ix])
 if p[a]@v[a,c]>p[a]@v[a,b]:b,c=c,b
 gap=v[a,c]-v[a,b];return dict(a=a,pre=b,other=c,route=np.where(gap>0,c,b).astype(int),mass=p[a].copy(),gap=gap,value=float(sc[ix]),information=float(p[a]@np.maximum(gap,0)))
def compact(f):return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in f.items()}
def agents(wire):
 path=ROOT/('wire_fit' if wire else 'fit1');meta=read(path/'exit.json');assert meta['complete']
 for k in ('long','short'):assert sha(path/(k+'.npz'))==meta['checkpoints'][k]['sha']
 prior=OLD/'practice_value_b'/'fit1';assert sha(prior/'credit.npy')==read(prior/'exit.json')['sha']
 return InquiryNet(path/'long.npz'),InquiryNet(path/'short.npz'),Actor(OLD/'fit1'/'response_profiles.npz'),np.load(prior/'credit.npy')
def propose(ctx,x,q,oq,N,G):
 long,short,prev,bt=N;pi,law=prev.law(ctx,x);o=symbol(oq);w=observe(pi,law,q,o);z=plan(law,w,q,oq[1]);old_a=int(z['a'])
 p,v=long.values(ctx,x,q,o);F={'long':compact(pairchoice(p,v)),'short':compact(short.propose(ctx,x,q,o)),'oldprobe':compact(fixed_a(p,v,old_a))}
 a=F['long']['a'];b=F['short']['a'];A=dict(read=a,book=a,coin=a,short=b,sbook=b,oldprobe=old_a,obook=old_a,v414b=old_a,v411=int(G));return F,A,z,law,w
def third(F,A,z,law,w,q,oq,x,sec,bt,j,head,coin):
 long,short,op=(F[k] for k in ('long','short','oldprobe'))
 def observed(f):return symbol(sec[str(f['a'])])
 def raw(f):return int(f['route'][observed(f)])
 u=sec[str(A['v414b'])];old,rec,pre,_,_=choose414(bt,x,law,w,z,A['v414b'],q,oq[1],symbol(u))
 v=Question(j.ct,oq,sec[str(A['v411'])]);b=dict(read=raw(long),book=long['pre'],coin=long['other'] if coin else long['pre'],short=raw(short),sbook=short['pre'],oldprobe=raw(op),obook=op['pre'],v414b=int(old),v411=int(v.pick(v.score(head,'full'))));return b,[int(pre),int(rec)]
def worker(args):
 i,out,wire=args;c,S,lib,ip,e,l,md,head,L,old=world415(i,out,wire);N=agents(wire);ct=Counter();phys=Counter();st=time.monotonic()
 for w in range(1 if wire else 8):
  Z,_,dp,aa,bb=S.panel('blind',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=Board(S,c,k,z,ref,'blind',w,e[k],l[k],f);rg=rng415(i,k,w,wire,True);pr=rng415(i,k,w,wire,True,217173);cases=[];jobs=[]
    for hh in rg.permutation(np.flatnonzero(z['reach']))[:(5 if wire else 32)]:
     r,pk=ordinary(E,L[k],z,int(hh),old[k],rg);cases.append(r);ct.update(ordinary=1,failed=r['failed'])
     if pk is None:continue
     j=Job(E,r,pk,md[k]);q=j.q;h=r['h'];E.stage='issue_first';E.log('first414',h,q);E.stage='first';one=j.tour(0,[q]);oq=one['y'][q];s=j.ct.first(oq)[0];ctx,x=encode(j.tr,r['g'],j.opts,j.ps);F,A,zz,law,ww=propose(ctx,x,q,oq,N,s);coin=int(pr.integers(2))
     E.stage='issue_second';E.log('nominate414',h,A,F,coin);E.stage='second';two=j.tour(1,A.values());sec={str(jj):val for jj,val in two['y'].items()};B,epair=third(F,A,zz,law,ww,q,oq,x,sec,N[-1],j,head,coin)
     E.stage='issue_third';E.log('respond414',h,B,epair);E.stage='third';three=j.tour(2,B.values());kept={n:int(samekeep(q,oq[1],A[n],two['y'][A[n]][1],B[n],three['y'][B[n]][1])) for n in AR}
     E.stage='locked';E.log('lock414',h,kept);r.update(q=q,A=A,F=F,coin=coin,B=B,legacy_pair=epair,first_test=one,second=two,third=three,lock=kept);jobs.append((r,j));ct.update(eligible=1)
    E.stage='sealed';E.log('endwave414',-1,[[r['h'],r['lock']] for r,j in jobs])
    for r,j in jobs:
     choices={v for f0 in r['F'].values() for v in (f0['pre'],f0['other'])}|set(r['legacy_pair']);missing=choices-set(r['B'].values());E.stage='observer'
     r['observer']=j.tour(2,missing) if missing else None;E.stage='held';menu=choices|{r['q'],*r['A'].values(),*r['B'].values()};r['held']=[j.tour(t,menu) for t in range(4,12)]
    dump(dp/(k+'_cases.json'),cases);phys.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb))
 return dict(i=i,counts=ct,physical=phys,seconds=time.monotonic()-st)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=ROOT/('wire_eval' if wire else 'blind1');mf=ROOT/('wire_fit' if wire else 'fit1');assert read(mf/'exit.json')['complete']
 if not wire:assert read(ROOT/'wire_eval'/'audit.json')['complete']
 ids=[0] if wire else list(range(8));begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,fit=sha(mf/'exit.json'),sources={x:sha(ROOT/x) for x in ('PROTOCOL.md','MODEL.md','PROBE_CONTROL.md','shared415.py','actor415.py','exam415.py')},prior=[sha(OLD/'fit1'/'response_profiles.npz'),sha(OLD/'practice_value_b'/'fit1'/'credit.npy')]))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rr));print([r['counts'] for r in rr])

