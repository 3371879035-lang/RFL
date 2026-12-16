"""Separate first-use native cohorts. Only run requested experiments before sealing; evaluate other alternatives strictly afterwards."""
from plant401 import Lab,V,j,put,P,OLD,Trained,utility
from course401 import PathReader,PastPaths,ctx,course,actions,measured,passive,SPAN,D
import pickle,sys,gzip,json,numpy as np,multiprocessing as mp,time,hashlib,traceback
from collections import Counter
def sd(z):return z['tr'],z['sub']
def native(args):
 i,pr,weights,out,cfg,wire=args;world=V.World(i,cfg,out);laws=j(V.LAST/'app1'/str(i)/'library.json');ip={k:V.init394(i,k)['augmented'] for k in 'UT'}
 base={k:Trained.load(OLD/'run2/portable'/str(i)/k,'live').model for k in 'UT'};chap={};M={m:PathReader.load(weights,m) for m in ('process','coarse','unread')}
 for k in 'UT':
  with (pr/str(i)/(k+'_last.pkl')).open('rb') as f:chap[k]=pickle.load(f)
 with (weights/'reference_paths.pkl').open('rb') as f:past=PastPaths(pickle.load(f))
 B=j(P/'path_contract.json');nw=B['wire']['panels'] if wire else B['panels'];nc=B['wire']['targets'] if wire else B['targets'];nf=B['wire']['suffixes'] if wire else B['suffixes'];total=Counter()
 for w in range(nw):
  Z,_,d,up,cos=world.panel('blind',w,84);outcomes={};counts=Counter();em=Counter()
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,laws[k],ip[k]);md=chap[k];E=Lab(world,cfg,k,z,b,'blind',w,base[k],f);H=md['inc'];rr=np.random.default_rng(B['seed']+i*814+w*9973+(k=='T'));sites=rr.permutation(np.flatnonzero(z['reach']))[:nc];cases=[];outcomes[k]=cases;em[k+'/scheduled']=len(sites)
    for nn0,h in enumerate(sites):
     E.stage='observe_history';anchor=E.anchor(int(h),0 if nn0%2==0 else int(rr.integers(5,13)))
     if anchor is None:continue
     a=anchor;cut=a['cut'];g=a['g'];B0,ids=md['bank'].context(a['X'],md['R']);q,rank=B0.query();pr0=B0.prior;raw=md['R'].raw(a['X']);n=B0.n;leg=actions(n);x=ctx(a['frame'],a['e'],g,a['req'][-1],a['did'][-1],pr0,raw);E.log('issue_question',a['id'],q,rank,pr0,md['bank'].keys[ids,1]);mem={};refs={};empty=np.zeros((SPAN,D),'f')
     def arm(t,p):
      if t not in refs:refs[t]=E.reference(a,t)
      if (t,p) not in mem:mem[t,p]=E.roll(a,t,'option',p,H,'actual_'+str(t)+'_'+str(p))
      return mem[t,p]
     def two(t,p,b):
      l=arm(t,p);r=arm(t,b);v=utility(refs[t]['bit'],l['bit'],g)-utility(refs[t]['bit'],r['bit'],g)
      return course(sd(l),sd(r),cut),measured(l['tr'],r['tr'],v,cut),[refs[t]['id'],l['id'],r['id']]
     E.stage='question_trial';first,obs,obs_ids=two(0,q,5);one=past.lookup(g,n,q,-1,obs,x,a['rt']);methods=['process','coarse','unread']+(['foreign'] if one is not None else []);proposals={};E.stage='issue_hypotheses'
     for name in methods:
      m=M['process' if name=='foreign' else name];z0=one[1] if name=='foreign' else first;pred=m.predict(x,q,leg,False,obs,np.zeros(3),z0,empty,pr0);p=leg[int(np.argmax(pred[:,0]))];vb=pred[leg.index(p),0];proposals[name]=dict(p=p,before=p if vb>0 else 4,first=pred.tolist(),donor0=one[0] if name=='foreign' else None);E.log('hypotheses',a['id'],name,leg,p,pred,obs_ids,proposals[name]['donor0'])
     E.stage='confirmation_trial';proof={p:two(1,p,4) for p in dict.fromkeys(v['p'] for v in proposals.values())};E.stage='decide'
     for name in list(proposals):
      v=proposals[name];p=v['p'];zz,ob1,confirm_ids=proof[p];z0=first;d1=None
      if name=='foreign':
       twof=past.lookup(g,n,q,p,ob1,x,a['rt'])
       if twof is None:v['first_only']=True;continue
       z0=one[1];d1,zz=twof
      m=M['process' if name=='foreign' else name];y=m.predict(x,q,[p],True,obs,ob1,z0,zz,pr0)[0];v.update(post=y.tolist(),conf=ob1.tolist(),proof=confirm_ids,donor1=d1,choice=p if y[0]>0 else 4)
     selected={nm:v['choice'] for nm,v in proposals.items() if 'choice' in v};E.log('choices_locked',a['id'],selected,proposals);E.stage='future';future=[];pathids=[];deferred=[]
     for t in range(2,2+nf):
      c=arm(t,4);r=refs[t];row={};ev={};dc=[]
      for p in leg:
       l=arm(t,p);delta=utility(r['bit'],l['bit'],g)-utility(r['bit'],c['bit'],g);row[p]=passive(l['tr'],c['tr'],delta,cut).tolist();ev[p]=l['id']
       if p==5:dc=l['dc']
      row[4]=[0.,0.,0.];ev[4]=c['id'];future.append(row);deferred.append(dc);pathids.append([r['id'],ev])
     cases.append(dict(root=a['rt'],h=int(h),anchor=a['id'],goal=g,cut=cut,nom=n,frame=a['frame'],q=q,opts=leg,prior=pr0.tolist(),obs=obs.tolist(),obs_ids=obs_ids,proposals=proposals,selected=selected,future=future,pathids=pathids,waited=deferred))
    counts.update(E.ct);em[k+'/used']=len(cases)
  put(d/'cases.json',outcomes);put(d/'cost.json',dict(native=counts,coverage=em,upstream=up,upstream_cost=cos));total.update(counts)
 return i,total
def launch(args):
 try:return native(args)
 except BaseException:
  (args[3]/('error_'+str(args[0])+'.txt')).write_text(traceback.format_exc(),encoding='utf8');raise
def main():
 wire='--wire' in sys.argv;pr=P/('wire1' if wire else 'run1');weights=P/('wire_path_model' if wire else 'path_model');out=P/sys.argv[1];out.mkdir();B=j(P/'path_contract.json');C=j(pr/'start.json')['cfg'];C['starts']['blind']=B['wire_start'] if wire else B['formal_start'];src=B['wire']['sources'] if wire else B['sources'];start=time.monotonic();files=('PATH_MODEL.md','path_contract.json','course401.py','path_extract401.py','path_train401.py','path_native401.py');put(out/'start.json',dict(cfg=C,contract=B,source_bounds=src,weights={n:hashlib.sha256((weights/n).read_bytes()).hexdigest() for n in ['process.npz','coarse.npz','unread.npz','receipt.json']},files={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in files}));good=False;cc=Counter()
 try:
  if not wire:
   while not (pr/'exit.json').exists():time.sleep(3)
   assert j(pr/'exit.json')['complete']
  with mp.get_context('spawn').Pool(min(3,len(src))) as pool:
   for i,c in pool.imap_unordered(launch,[(i,pr,weights,out,C,wire) for i in src]):cc.update(c);print(i,c,flush=True)
  good=True
 finally:put(out/'exit.json',dict(complete=good,cost=cc,wall=time.monotonic()-start))
if __name__=='__main__':main()
