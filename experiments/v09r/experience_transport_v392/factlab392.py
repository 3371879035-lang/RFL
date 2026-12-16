from practice392 import *
from factmodel392 import FactNet,FActor,train,FN
import argparse,time
from concurrent.futures import ProcessPoolExecutor
from stream391 import signed
def history(i,src,cut):
 old=arr(E/'facts'/f'{i}.npz');all0={};M={k:models(i,k) for k in K}
 for k in K:
  t=k+'_';q={nm:old[t+nm] for nm in ('ids','g','u','role','x','inc','reach','B','bits','exe')};all0[k]=[take(q,q['reach'].all(1))]
 for j in range(cut):
  d=src/str(i)/f'{j:03}_practice';part=js(d/'result.json')['part']
  if part!='discover':continue
  F=arr(d/'before_scout.npz');receipts={tuple(k):(ob,ss,ee) for k,ob,ss,ee in gziprows(d/'public_receipts.jsonl.gz')};native={tuple(key):(bits,rc) for key,bits,tr,rc in gziprows(d/'native.jsonl.gz')};facts=js(d/'fact_tickets.json')
  for k in K:
   rows=[v for v in facts[k+'/ask']['paid'] if v['paired']];n=len(rows)
   if not n:continue
   t=k+'_';h=np.array([v['h'] for v in rows]);u=F[t+'u'][h];ids=F[t+'ids'][h];ab=F[t+'ab'][h];ky=F[t+'ky'][h];pre=F[t+'pre'][h];g=F[t+'g'][h];role=F[t+'role'][h];Bs=[];O=np.zeros((n,2,len(LIVE_NAMES)),np.float32);nom=np.zeros((n,2),int);R=np.zeros((n,2,4),int);bits=R.copy();ok=np.ones_like(nom,bool)
   for l,v in enumerate(rows):
    root=int(ids[l]);prefix=tuple(map(int,ky[l]));assert root==v['root'];B0=native[prefix+(int(ab[l,0]),-1)][0];assert B0==v['B'];Bs.append(B0)
    for p in (0,1):
     pr=prefix+(int(ab[l,p]),);ob,sb,ee=receipts[pr];nom[l,p]=ob[-1][9];O[l,p]=livefeatures(ob[3],ob[4],sb[3],ee[3])
     for ar in range(4):
      bz,rc=native[pr+(-1 if ar==nom[l,p] else ar,)];assert rc[4][1]==ar and bz==v['bn' if p==u[l] else 'bf'][ar];bits[l,p,ar]=bz;R[l,p,ar]=rc[4][2]
   views=[extract(pre,O,ok,nom,role,np.full(n,p,int),*M[k]) for p in (0,1)];all0[k].append(dict(ids=ids,g=g,u=u,role=role,x=np.stack([v for v,_ in views],1),inc=np.stack([a for _,a in views],1),reach=ok,B=np.array(Bs),bits=bits,exe=R))
 return {k:join(li) for k,li in all0.items()},{k:[len(li[0]['ids']),sum(len(v['ids']) for v in li[1:])] for k,li in all0.items()}
def gziprows(p):
 with gzip.open(p,'rt',encoding='utf8') as f:yield from map(json.loads,f)
def real_session(st,k,idx,z,pre,nat,role,ab,g,model,md):
 s=st.s;root=int(z['ids'][idx]);ky=z['ky'][idx];ep=B.p.Port(*s.native_args(root),when=-1,move=None);O=[];Q=[];A=[];events=[]
 def pub():v,n=ep.public();return [*v,int(n)]
 def step(t,req):
  n=O[-1][-1];a=int(n if req<0 else req);ep.when=t;ep.move=None if a==n else a;ep.step();q=ep.receipt;assert q['submitted']==a;Q.append(a);A.append(int(q['executed']))
 for t,a in enumerate(ky[1:]):O.append(pub());step(t,int(a))
 O.append(pub());assert O==z['O'][idx] and Q==z['Q'][idx] and A==z['A'][idx]
 ch,uu,leaf=model.early_choice(pre[:1],np.array([nat]));p=int(uu[0]);a=int(ab[p]);events.append(dict(t=3,first=p,request=a,early=int(ch[0]),public=O[-1]));step(3,a);r4=-1
 if ep.live:
  ob=pub();obs=np.zeros((1,2,len(LIVE_NAMES)),np.float32);nom=np.full((1,2),-1,int);reach=np.zeros((1,2),bool);obs[0,p]=livefeatures(O[-1],ob,Q[-1],A[-1]);nom[0,p]=ob[-1];reach[0,p]=True;X,inc=extract(pre[None],obs,reach,nom,np.array([role]),np.array([p]),*md);pred=model.predict(X,np.array([g]),inc);r4=int(inc[0] if ch[0]==0 else pred['late'][0]);events.append(dict(t=4,receipt=[Q[-1],A[-1]],public=ob,inc=int(inc[0]),request=r4));O.append(ob);step(4,r4)
 te=ep.finish();return dict(root=root,g=int(g),first=p,request4=r4,end=int(te.result),steps=len(te.trace),events=events)
def native_panel(st,c,src,i,k,z,md,MF,ph,j,dd,gprefix,gterminal,dedup,pcache,witness,opts):
 ab,case,pre=st.candidates(k,z);ids=z['ids'];n=len(ids);g=z['g'];role,u=orient(ids,pre,*md,i);ix=np.arange(n);early,slot,leaf=MF.early_choice(pre[:,0],u);rng=np.random.default_rng(392772917+i*171+int(k=='T')*307+j*1181+int(ph=='trial')*787);audit=np.sort(rng.choice(n,(n+9)//10,replace=False));npz(dd/(k+'_before_earlier_action.npz'),ids=ids,ab=ab,g=g,role=role,u=u,early=early,chosen_first=slot,leaf=leaf,audit=audit,ky=z['ky'],pre=pre)
 sessions={}
 for h in audit:
  rr=real_session(st,k,int(h),z,pre[h],int(u[h]),int(role[h]),ab[h],int(g[h]),MF,md);sessions[int(h)]=rr;witness.write(json.dumps(dict(k=k,h=int(h),**rr),separators=(',',':'))+'\n')
 S=st.s;nom=np.full((n,2),-1,int);reach=np.zeros((n,2),bool);O=np.zeros((n,2,len(LIVE_NAMES)),np.float32)
 for h in range(n):
  for p in (0,1):
   pref=tuple(map(int,z['ky'][h]))+(int(ab[h,p]),)
   if pref not in pcache:
    ob,q,e=S.open_prefix(pref[0],pref[1:]);pcache[pref]=(ob,q,e);gprefix.write(json.dumps([pref,ob,q,e],separators=(',',':'))+'\n')
   ob,q,e=pcache[pref];assert ob[:4]==z['O'][h] and q[:3]==z['Q'][h] and e[:3]==z['A'][h]
   if len(ob)==5:nom[h,p]=ob[-1][9];reach[h,p]=True;O[h,p]=livefeatures(ob[3],ob[4],q[3],e[3])
 views=[extract(pre,O,reach,nom,role,np.full(n,p,int),*md) for p in (0,1)];X=np.stack([x for x,a in views],1);inc0=np.stack([a for x,a in views],1);inc=np.maximum(inc0,0);pr=MF.predict(X.reshape(2*n,-1),np.repeat(g,2),inc.reshape(-1));cmd=pr['cmd'].reshape(n,2,-1);late=pr['late'].reshape(n,2);act={}
 for m,nm in enumerate(FN):act[nm]=(u.copy(),cmd[ix,u,m])
 act['late']=(u.copy(),late[ix,u]);act['other']=(1-u,late[ix,1-u]);act['early']=(slot.copy(),np.where(early==0,inc[ix,slot],late[ix,slot]));act['base']=(np.zeros(n,int),np.maximum(nom[:,0],0))
 if ph=='blind':act['selected']=act[opts['local']];act['project']=act[opts['project']]
 npz(dd/(k+'_before_terminal.npz'),x=X,inc=inc0,nom=nom,reach=reach,**{m:np.c_[v[0],v[1]] for m,v in act.items()},joint=pr['joint'].astype('float32'),exe=pr['pje'].astype('float32'),qe=pr['qe'].astype('float32'),qae=pr['qae'].astype('float32'),pb=pr['pb'].astype('float32'),v=pr['v'].astype('float32'))
 bits=np.zeros((n,2,4),int);exe=np.full((n,2,4),-1,int)
 for h in range(n):
  for p in (0,1):
   pref=tuple(map(int,z['ky'][h]))+(int(ab[h,p]),);ob,ss,ee=pcache[pref]
   for ar in range(4):
    key=pref+(-1 if not reach[h,p] or ar==nom[h,p] else ar,)
    if key not in dedup:
     bz,tr,rc=S.factorial_route(key[0],key[1:]);assert [v[0]+[v[1]] for v in tr[:4]]==ob[:4] and ss==[z0[1] for z0 in rc[:4]] and ee==[z0[2] for z0 in rc[:4]]
     if reach[h,p]:assert rc[4][1]==ar and tr[4][0]+[tr[4][1]]==ob[4]
     dedup[key]=(bz,int(rc[4][2]) if reach[h,p] else -1,len(tr));gterminal.write(json.dumps([key,bz,tr,rc],separators=(',',':'))+'\n')
    bit,e4,_=dedup[key];bits[h,p,ar]=bit;exe[h,p,ar]=e4
 B0=bits[ix,0,np.maximum(nom[:,0],0)];Y=yscore(B0[:,None,None],bits,g[:,None,None]);ys={m:Y[ix,f,a] for m,(f,a) in act.items()}
 for h,v in sessions.items():
  f=int(act['early'][0][h]);a=int(act['early'][1][h]);assert f==v['first'] and (not reach[h,f] or a==v['request4']) and v['end']==bits[h,f,a]
 npz(dd/(k+'_actual.npz'),bits=bits,exe=exe,B=B0,**ys)
 if ph=='trial':
  own=int(ys['own'].sum());win='own'
  for m in ('late','early'):
   if ys[m].sum()>ys[win].sum():win=m
  opts.update(local=win,project=win if ys[win].sum()>0 else 'base')
 return {m:dict(n=n,safe=int((v>0).sum()),lost=int((v<0).sum()),net=int(v.sum()),adv=int((v-ys['own']).sum())) for m,v in ys.items()},len(sessions),sum(v['steps'] for v in sessions.values())
def job(arg):
 i,c,r,src,cut,w=arg;B.setup_cpu();torch.set_num_threads(1);st=Study391(i,c,r);d=st.d;z,lengths=history(i,src,cut);md={k:models(i,k) for k in K};MF={};trainlog={};masks={};opts={k:{} for k in K}
 for k,z0 in z.items():
  m,l=train(z0,screens(i,k,7779),36 if w else 480);MF[k]=m;trainlog[k]=dict(**l,groups=lengths[k]);masks[k+'_ids']=z0['ids'];masks[k+'_fold']=hashcode(z0['ids'],3928553)%10
 policy_save(d/'before_any_new_task.pt',{k:m.state() for k,m in MF.items()});put(d/'training.json',trainlog);npz(d/'disjoint_training_roles.npz',**masks);co=Counter();out=defaultdict(Counter)
 for ph,num in [('trial',1),('blind',1 if w else 2)]:
  for j in range(num):
   ss,P,up=st.s.public_sites(ph,j);dd=d/f'{j:03}_{ph}';co.update({ph+'/up_'+k:int(v) for k,v in up.items()});dedup={};prefix={}
   with gzip.open(dd/'receipts.jsonl.gz','xt',encoding='utf8',compresslevel=1) as pfile,gzip.open(dd/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as tfile,gzip.open(dd/'uninterrupted.jsonl.gz','xt',encoding='utf8',compresslevel=1) as witness:
    for k in K:
     sc,n0,st0=native_panel(st,c,src,i,k,ss[k],md[k],MF[k],ph,j,dd,pfile,tfile,dedup,prefix,witness,opts[k]);co.update({ph+'/uninterrupted':n0,ph+'/uninterrupted_steps':st0})
     for nm,m in sc.items():out[ph+'/'+k+'/'+nm].update(m)
   co.update({ph+'/other_routes':len(dedup),ph+'/other_terminal_steps':sum(v[2] for v in dedup.values()),ph+'/preview_steps':sum(len(v[1]) for v in prefix.values())});st.s.free(P)
  if ph=='trial':put(d/'whole_trial_choices.json',opts)
 v=dict(cost=co,policies=out,training=trainlog,choices=opts);put(d/'summary.json',v);return v
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;src=E/('wire1' if w else 'run1');c=js(src/'start.json')['cfg'];cut=8 if w else next(l['waves'] for l in map(json.loads,(src/'practice.jsonl').read_text().splitlines()) if l['seconds']>=600)
 if not w:assert all((src/str(i)/'time_600.pt').is_file() for i in c['sources'])
 c.update(phases=dict(practice=180,trial=240 if w else 1200,blind=240 if w else 900),starts=dict(practice=1801000000,trial=1867000000 if w else 1807000000,blind=1873000000 if w else 1813000000))
 r=E/('fact_wire1' if w else 'fact1');r.mkdir();start=time.monotonic();put(r/'start.json',dict(cfg=c,through_waves=cut,pins={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [E/'FACT_MODEL.md',E/'factmodel392.py',Path(__file__),E/'facts/receipt_readback.json']}));ok=False;cost=Counter();P=defaultdict(Counter);choices=Counter()
 try:
  with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as p:
   for q in p.map(job,[(i,c,r,src,cut,w) for i in c['sources']]):
    cost.update(q['cost'])
    for nm,m in q['policies'].items():P[nm].update(m)
    for k,opts in q['choices'].items():
     choices.update(k+'/'+nm+'/'+v for nm,v in opts.items())
  put(r/'summary.json',dict(cost=cost,policies=P,choices=choices));ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-start))
if __name__=='__main__':main()
