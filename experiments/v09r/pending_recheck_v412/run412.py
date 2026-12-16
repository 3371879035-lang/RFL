from infra412 import *
from memory412 import *
def fp_live(E,r,t,j):
 return fingerprint(E.visible[t['ids'][0]],E.visible[t['ids'][2][j]],r['opts'][j],t['y'][j])
def ids(ls):return [[int(l['mem']['seq']),int(l['mem']['j']),int(l['j'])] for l in ls]
def brief(plan):
 return [[x['score'],x['ind'],x['receiver'],x['direct'],x['pre'],x['old'],x['recv_pos'],x['recv_only']] for x in plan]
def native_wave(E,z,k,L,old,rg,rr,md,head,W,wire):
 rec=[];allruns=[];donors={};pool=[];prevB=None;ix=0;steps=Counter();exam=[]
 for hh in rg.permutation(np.flatnonzero(z['reach']))[:24]:
  r,pack=ev.ordinary(E,L,z,int(hh),old,rg);rec.append(r);steps.update(ordinary=1,fail=int(r['failed']),eligible=int(pack is not None))
  if not pack:continue
  tr,trip=pack;ct,cs,sc=do1(E,tr,md,head,r,trip);q,s,b=r['q'],r['s'],r['b0'];f1=r['first_test'];f2=r['second_test'];h=r['h'];rt=r['rt'];pub=pack_public(ct,sc,b,f1['y'][q],f2['y'][s]);p0=fp_live(E,r,f1,q);p1=fp_live(E,r,f2,s)
  slot=ix%6;ix+=1
  if slot==0:pool=[];donors={};prevB=None
  last={n:b for n in ALL};mark={};ret={}
  if slot<4:kind='anchor'
  elif slot==4:
   kind='receiver';ls=links(pool,pub);perm=list(map(int,rr.permutation(len(ls))));idx,plans=choose(pub,ls,W,perm);last={n:ls[j]['j'] if j>=0 else b for n,j in idx.items()}
   mark=dict(links=ids(ls),perm=perm,choice=idx,forecasts=brief(plans))
  else:
   kind='payer';ls,idx,plans,byfp,rb=prevB;use,cost,fc=funding(pub,ls,idx,plans,byfp,W);last={n:-1 if use[n] else b for n in ALL};targets={n:ids([ls[idx[n]]])[0][:2] if use[n] else None for n in ALL};mark=dict(return_to=targets,price=cost,donor_prepost=fc,recipient=rb)
  E.stage='issue_third';E.log('allocate412',h,slot,rt,last,mark);E.stage='local_third';third=trip(2,[a for a in last.values() if a>=0]);initial={n:(keep3(pub,j,third['y'][j]) if j>=0 else keep2(pub)) for n,j in last.items()};r.update(slot=slot,kind=kind,third=third,last=last,initial=initial,final=dict(initial),plan=mark);allruns.append((r,trip))
  if kind=='anchor':
   donors[rt]=(r,trip);mem=pending(pub,b,initial['v411'],rt,[(q,pub['o'],p0),(s,pub['y'],p1),(b,third['y'][b],fp_live(E,r,third,b))]);pool+=mem;r['pending']=[d['j'] for d in mem]
  if kind=='receiver':prevB=(ls,idx,plans,{j:fp_live(E,r,third,j) for j in third['y']},rt)
  if kind=='payer':
   for dr in sorted({a[0] for a in targets.values() if a is not None}):
    orig,oldtrip=donors[dr];js=[a[1] for a in targets.values() if a is not None and a[0]==dr];E.stage='return_old';val=oldtrip(3,js);ret[str(dr)]=val
    for n,a0 in targets.items():
     if a0 is not None and a0[0]==dr:
      j=a0[1];assert orig['final'][n]==-1;orig['final'][n]=j if val['y'][j][1]>0 else -1
   r['returns']=ret
  E.stage='lock_case';E.log('local_lock412',h,initial,{str(key):orig['final'] for key,(orig,trip0) in donors.items()} if kind=='payer' else {})
 E.stage='seal';E.log('final412',-1,[[a['h'],a['rt'],a['final']] for a,_ in allruns]);E.stage='independent_visits'
 for r,trip in allruns:r['future']=[trip(t,range(6)) for t in range(4,12)]
 return rec,steps
def worker(arg):
 i,out,trained,wire=arg;c,S,lib,ip,e,l,md,head,L,prev=setup(i,out,wire)
 with np.load(trained/'freeze.npz',allow_pickle=False) as f:W={n:f[n] for n in f.files}
 st=time.monotonic();cnt=Counter();cost=Counter();up=Counter()
 for w in range(2 if wire else 32):
  Z,_,dp,aa,bb=S.panel('blind',w,84);up.update(aa);up.update(bb);cc=Counter()
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=Board(S,c,k,z,ref,'blind',w,e[k],l[k],f);rg=rng_for(i,k,'blind',w,wire);rr=np.random.default_rng(41227291+i*859433+w*16411+int(wire)*33861+(k=='T')*23233)
    cases,ns=native_wave(E,z,k,L[k],prev[k],rg,rr,md[k],head,W,wire);cnt.update(ns);cc.update(E.ct);dump(dp/(k+'_cases.json'),cases)
  dump(dp/'usage.json',dict(native=cc,screen=aa,aux=bb));cost.update(cc)
 return dict(i=i,n=cnt,cost=cost,upstream=up,seconds=time.monotonic()-st)
def run():
 mode,fit,name=sys.argv[1:4];ids0=modes(mode);train=P/fit;wire=mode=='wire';assert read(train/'start.json')['mode']==mode and read(train/'exit.json')['freeze']==sha(train/'freeze.npz')
 out=make(name);start=time.monotonic();dump(out/'start.json',dict(mode=mode,train=fit,weights=sha(train/'freeze.npz'),sources=ids0,sha={f:sha(P/f) for f in ('MODEL.md','PROTOCOL.md','infra412.py','memory412.py','run412.py','training412.py')}))
 with ProcessPoolExecutor(len(ids0)) as ex:rr=list(ex.map(worker,[(i,out,train,wire) for i in ids0]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,workers=rr));print([(v['i'],v['n']) for v in rr])
if __name__=='__main__':run()
