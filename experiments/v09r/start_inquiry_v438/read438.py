from field438 import *
from readback437 import check_path,extension,eq,receipt,next_tag
def postcheck(table,code,obs):
 v=np.array(table)[code]
 if v.sum():eq((v/v.sum()).tolist(),obs)
 else:assert obs is None
def one(tag,q,s,d,vp,rout,t0,cal,pre):
 assert tag('buy_route')==[t0,rout];rules=q['r'];g=q['g'];t,fr,to=rules[d//2];base=0
 if rout=='D':
  m,base,l,h,post=tag('first');a,b=ED[d];lo,nl=check_path(l,t+1,a,rules);hi,nh=check_path(h,t+1,b,rules);assert base==nl+nh
  assert l['sub'][:t]==h['sub'][:t] and l['did'][:t]==h['did'][:t] and all(hi[j]==v for j,v in lo.items() if j<=t)
  assert m==birth(l['sub'][t] if nl>t else None,fr,l['did'][t] if nl>t else None,h['did'][t] if nh>t else None,lo.get(t+1),hi.get(t+1))
  sg=m%5;postcheck(pre['diag_joint'],sg,post);s.first(d,m);iq=s.best(s.score(),'ratio');set_reliability(s,*cal);ix,tick=tag('question');assert ix==iq;eq(tick,s.question(iq,s.nominate(s.w,s.nn)[0]))
 else:iq=PR+vp-1;assert tag('question')==[iq,None]
 if iq<WAIT:
  dt,l2,h2,z,extra=tag('wait');assert rout=='D' and dt==LAGS[iq//9];extension(l,l2);extension(h,h2);ll,nll=check_path(l2,t+dt,a,rules);hh,nhh=check_path(h2,t+dt,b,rules)
  assert z==reading(hi.get(t),ll.get(t+dt),hh.get(t+dt))[iq%9] and extra==nll+nhh-base
 else:
  raw,z,extra,firstpost=tag('practice');ed,cs,price=receipt(raw,rules,g);assert raw['t']==t0+1
  if iq<PR:edge=EDGEQ[iq-SW];ms=ED[edge];assert z==ed[edge]//12
  else:v=iq-PR+1;ms=(0,v);assert z==cs[v]
  assert set(raw['ctrl'])==set(map(str,ms)) and price(ms)==extra
  if rout=='P':sg=int(EFFECT[z]);post=firstpost;postcheck(pre['practice_joint'],sg,post)
  else:assert firstpost is None
 w,n=s.observe(iq,z) if rout=='D' else s.update(s.prior,s.nn,vp,z);nom,pr=tag('nominate');assert nom==s.nominate(w,n)[0];eq(pr,(s.forecast(w,n)@EYE).tolist())
 raw,y,cc=tag('confirm');assert raw['t']==t0+2 and set(raw['ctrl'])=={'0',str(nom)};_,cs,bill=receipt(raw,rules,g);assert y==cs[nom] and bill((0,nom))==cc;ww,nn=s.update(w,n,nom,y);act=s.leave(ww,nn,nom)
 log=tag('locked');eq(log,dict(which=rout,t=t0,act=act,nom=nom,confirm=y,steps=base+extra+cc,q=iq,z=z,first=sg));log['post']=post;log['prefix_steps']=base;return log
def worker(i):
 bank,k=frozen();forest,dep,rho=load_forest();strength=rd(S/'strength.json');cal=(strength['alpha'],strength['beta']);o=H/'field';f=o/f'run_{i}.jsonl.gz';assert dig(f)==rd(o/f'exit_{i}.json')['sha'];rows=[]
 with gzip.open(f,'rb') as h:
  seq=iter(map(json.loads,h));tag=lambda t:next_tag(t,seq)
  for kk,val in seq:
   assert kk=='start';q,ties,d,vp,ch,pre=val;r=q['r'];g=q['g'];assert not q['original']['bit']&g
   for tm,raw in enumerate(ties):
    assert tm==raw['t'] and V[receipt(raw,r,g)[1][3]]==0 and q['ties'][tm]==[raw['ctrl']['0']['bit'],raw['ctrl']['3']['bit'],raw['ref']['bit']]
   np.testing.assert_array_equal(q['x'],e.packx(q['original'],r,g,q['ties']));s,dd,v0,x=context(q,bank,k);assert d==dd and v0==vp
   eq(report_one(predict(forest,x[None,:],dep,rho)[0]),pre);assert ch==('D' if pre['adv']>0 else 'P');locks=[]
   for t0 in (10,16):locks.append({a:one(tag,q,s,d,vp,a,t0,cal,pre) for a in (ch,'P' if ch=='D' else 'D')})
   yy=[]
   for t in range(40,88):
    raw,ed,c=tag('held');assert raw['t']==t and set(raw['ctrl'])=={'0','1','2','3'};es,cs,_=receipt(raw,r,g);assert ed==[es[v] for v in range(4)] and c==[cs[v] for v in (1,2,3)];yy.append(c)
   assert tag('end')==q['root'];rows.append(dict(root=q['root'],source=[i,q['k'],q['w'],q['h']],start=ch,p=pre,locks=locks,held=yy))
 assert len(rows)==rd(o/f'exit_{i}.json')['n'];dst=o/f'rows_{i}.json.gz'
 with gzip.open(dst,'xt',encoding='utf8',compresslevel=2) as fp:fp.write(enc(rows))
 return dict(i=i,n=len(rows),sha=dig(dst),roots=list({r['root'] for r in rows}))
if __name__=='__main__':
 o=H/'field';assert rd(o/'done.json')['workers']
 with ProcessPoolExecutor(8) as pp:r=list(pp.map(worker,range(8)))
 test=set.union(*(set(z.pop('roots')) for z in r));past=set(rd(H/'fit'/'history_roots.json'));inner=set(np.load(S.parent/'fit'/'all_id.npy').tolist())
 assert not test.intersection(past|inner);wr(o/'read.json',dict(utc=time.time(),cases=sum(z['n'] for z in r),blind_roots=len(test),outer_training_roots=len(past),inner_library_all=len(inner),overlap=0,shards=r,code=dig(Path(__file__))));print(len(test),flush=True)

