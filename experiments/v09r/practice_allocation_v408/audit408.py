"""Read-only trajectory and credit reconstruction. No simulator or collector."""
from pathlib import Path
import sys,os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
P=Path(__file__).resolve().parent;S=P.parent/'sleep_lessons_v407';sys.path.insert(0,str(S));BANK=S/'prior_precision'/'feedback407b'
from audit407 import j,sha,write,uc,nsteps,reconstruct
from learner407 import design,model,question
from decision408 import Case,shape,emp,keep,other
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
import json,gzip,numpy as np,hashlib,time
def ck(a,b):assert np.allclose(a,b,atol=8e-10,rtol=2e-9),(np.shape(a),np.shape(b),np.max(abs(np.array(a)-np.array(b))))
def tagmap(raw):
 marks={};paths={};ct=Counter()
 with gzip.open(raw,'rt',encoding='utf8') as f:
  for ix,row in enumerate(f):
   a=json.loads(row);k,stage,tag=a[:3]
   if tag in ('episode','ref','edit'):
    ky=(k,a[3]);assert ky not in paths;paths[ky]=a,ix;ct['episodes']+=1;ct['steps']+=nsteps(a)
    if tag=='ref':ct['refs']+=1
    if tag=='edit':ct['conditional_edits']+=1
   elif tag in ('issue_B','query','first_proposal','allocation','lock'):
    ky=(k,a[3],tag);assert ky not in marks;marks[ky]=a,ix
 return marks,paths,ct
def paired(z,k,h,g,t,opts,v,range_ix):
 b,bi=z[k,v[0]];rf,ri=z[k,v[1]];yy={};step={};assert b[4:6]==rf[4:6]==[h,t]
 assert range_ix[0]<bi<range_ix[1] and range_ix[0]<ri<range_ix[1]
 for j0,eid in v[2].items():
  e,ei=z[k,eid];jj=int(j0);assert range_ix[0]<ei<range_ix[1]
  yy[jj]=reconstruct(b,rf,e,opts[jj],g);step[jj]=nsteps(b)+nsteps(rf)+nsteps(e)
 return yy,step,[int(bool(b[8]&g)),uc(b[8],rf[6][7],g)]
def matrix_updates(acc,rows):
 if rows:
  X=np.vstack([a for a,b,w in rows]);y=np.concatenate([b for a,b,w in rows]);ww=np.concatenate([w for a,b,w in rows]);acc[0]+=(X.T*ww)@X;acc[1]+=X.T@(ww*y);acc[2]+=sum(ww)
def number(a):return {str(k):v for k,v in a.items()}
def meter(rec,Y,G,B,stps,role):
 a,b=rec['plan'][role];f=rec['keep'][role];tested={a} if b is None else {a,b};val=(Y[f] if f!=-1 else 0.);gg=(G[f] if f!=-1 else 0.)
 avail=max([0.]+[Y[i] for i in tested]);best=max(max(Y),0);base_goal,base_utility=B
 return dict(n=1,opportunity=int(best>0),first_hit=int(Y[a]>0),first_u=Y[a],covered=int(avail>0),miss_selection=int(best>0 and avail==0),miss_retention=int(avail>0 and val<=0),
  kept=int(f!=-1),help=int(val>0),harm=int(val<0),kept_flat=int(f!=-1 and val==0),branch_repeats=int(b==a),second_only_help=int(b is not None and b!=a and Y[a]<=0 and Y[b]>0),
  first_nonpositive_recovered=int(val>0 and f==a and rec['o1'][str(a)][1]<=0),potential=avail,regret=best-val,gain=val,goal_delta=gg,utility=base_utility+val,goal=base_goal+gg,
  online_steps=stps[0]+stps[1][a]+(stps[2][b] if b is not None else 0),online_episodes=6 if b is None else 9)
COMPS=[('new_empirical','old_repeat'),('repeat','new_empirical'),('switch','repeat'),('adaptive','old_repeat'),('adaptive','repeat'),('adaptive','switch'),('adaptive','coin'),('adaptive','constant'),('adaptive','end_only'),('adaptive','old_once')]
def run(args):
 out,i=args;D=out/'models'/str(i);meta=j(D/'exit.json');ref=j(D/'fixed_input.json');assert all(sha(BANK/f)==v for f,v in ref.items())
 val=np.load(D/'value_frozen.npz');pol=np.load(D/'policy_frozen.npz');assert all(np.array_equal(val[name],pol[name]) for name in val.files if '_read_' in name)
 dn,dr=shape();stats={};cards={};rootsets={k:set() for k in 'UT'};source=out/'capture'/str(i)
 for k in 'UT':
  with np.load(BANK/f'{i}_{k}.npz') as fp:cards[k]=(fp['warm'],fp['history'],fp['X'],fp['Y'],np.load(BANK/f'{i}_{k}_inverse.npy'))
  for m in ('full','end'):
   stats[k,m,'read']=[np.eye(dn)*4,np.zeros(dn),0.];stats[k,m,'route']=[np.eye(dr)*4,np.zeros(dr),0.]
 counts={};physical={};metrics=defaultdict(Counter);comp=defaultdict(Counter);router=Counter();tech=defaultdict(Counter);past=Counter();steps0=Counter();flags=Counter();checksum=hashlib.sha256()
 loads=('practice','trial','blind')
 for ph in loads:
  n=Counter();phy=Counter()
  for wi in range(meta['counts'][ph]['waves']):
   d=source/f'{wi:03}_{ph}';cards0=j(d/'cards.json');rawf=d/'native.jsonl.gz';marks,raw,ct=tagmap(rawf);assert ct==Counter(j(d/'usage.json')['native']);phy.update(ct);checksum.update(sha(rawf).encode())
   for k in 'UT':
    w0,roots,Xb,Yb,g0=cards[k];ix={v:n1 for n1,v in enumerate(roots)};items=cards0[k];assert len(items)==len(set(items))==16
    c=Xb[[ix[v] for v in items]];y=Yb[[ix[v] for v in items]];W=w0+g0@c.T@np.linalg.solve(np.eye(len(c))+c@g0@c.T,y-c@w0)
    ext=d/(k+'_cases.json');checksum.update(sha(ext).encode());rbs={m:[] for m in ('full','end')};rts={m:[] for m in rbs}
    for r in j(ext):
     h,g=r['h'],r['goal'];rt=r['rt'];assert rt not in rootsets[k] and rt not in ix;rootsets[k].add(rt);dom=(dict(practice=78140800000,trial=79140800000,blind=80140800000) if out.name.startswith('wire') else dict(practice=73140800000,trial=74140800000,blind=75140800000))[ph];assert dom<=rt<dom+6500000
     b,oi=raw[k,r['first'][0]];rf,ri=raw[k,r['first'][1]];assert b[4:6]==rf[4:6]==[h,-1] and r['failed']==(not bool(b[8]&g));assert marks[k,h,'issue_B'][1]<min(oi,ri)
     n['ordinary']+=1;n['failed']+=r['failed'];steps0[ph]+=nsteps(b)+nsteps(rf)
     if 'q' not in r:assert (k,h,'query') not in marks;continue
     n['eligible']+=1;opts=r['opts'];q=r['q'];mq,iq=marks[k,h,'query'];mf,ifst=marks[k,h,'first_proposal'];ma,ial=marks[k,h,'allocation'];ml,il=marks[k,h,'lock']
     assert len(opts)==len(set(map(tuple,opts)))==4 and all(b[10][t]==a and a!=to for t,a,to in opts)
     assert max(oi,ri)<iq<ifst<ial<il and mq[4:]==[opts,q] and mf[4:]==[r['aa'],r['oldnom']] and ma[4:]==[r['plan'],r.get('oldlock'),r['alloc']] and ml[4]==r['keep']
     y0,st0,_=paired(raw,k,h,g,0,opts,r['diag'],(iq,ifst));y1,st1,_=paired(raw,k,h,g,1,opts,r['step1'],(ifst,ial));y2,st2,_=paired(raw,k,h,g,2,opts,r['step2'],(ial,il))
     assert y0[q]==r['o0'] and number(y1)==r['o1'] and number(y2)==r['o2'] and set(y0)=={q} and set(y1)==set(r['aa'].values()) and set(y2)=={b for _,b in r['plan'].values() if b is not None}
     X=design(b[9],g,opts);pp,vv=model(W,X);# original diagnostic excludes the withheld fifth option: the other four determine its choice.
     mm=pp.mean(1);ind=int(np.argmax((pp*np.log(pp/mm[:,None,:])).sum(axis=(1,2))*.5));assert q==ind;cs=Case(X,pp,vv,opts,q);h0=[(q,y0[q])]
     psel=pp[q,:,y0[q][0]];legacy=vv@(psel/psel.sum());legacy[q]=.5*(legacy[q]+y0[q][1]);assert int(np.argmax(legacy))==r['oldnom']
     trans=[];base=[]
     for t,f in enumerate(r['future'],3):
      z,_,ou=paired(raw,k,h,g,t,opts,f['ids'],(il,10**20));assert number(z)==f['y'] and ou==f['base'] and set(z)==set(range(4));trans.append([z[j0] for j0 in range(4)]);base.append(ou)
     assert len(trans)==(8 if ph=='blind' else 4);data=np.array(trans);Y=data[:,:,1].mean(0);G=data[:,:,2].mean(0);B=np.mean(base,axis=0)
     if ph=='practice':
      a=r['aa']['explore'];al=r['alt']['explore'];assert a!=al;assert r['first_random'] or a==r['oldnom'];assert r['alt_random'] or al==other(legacy,a);assert r['keep']=={}
      h1=h0+[(a,y1[a])];views=[(h0,list(range(4))),(h1,list(range(4))),(h1+[(a,y2[a])],[a]),(h1+[(al,y2[al])],[a,al])]
      for tag in rbs:
       for hh,ids in views:
        Z=cs.phi(hh,tag=='full')[ids];rbs[tag].append((Z,Y[ids]-vv[ids,1],np.full(len(ids),1/(4*len(ids)))))
      continue
     branchvals={};iss={}
     for tag in rbs:
      fv=pol[k+'_'+tag+'_read_w'];pred=lambda H:cs.v[:,1]+cs.phi(H,tag=='full')@fv
      score=pred(h0);a=int(np.argmax(score));assert a==r['aa'][tag]
      h1=h0+[(a,y1[a])];sc=pred(h1);alt=other(sc,a);assert alt==r['alt'][tag]
      dx=cs.dphi(y0[q],a,y1[a],alt,score,sc,tag=='full');flag=float(dx@pol[k+'_'+tag+'_route_w'])
      if ph=='blind':ck(flag,r['alloc'][tag]);ck(score,r['rank_before_first'][tag]);ck(sc,r['rank_after_first'][tag])
      else:ck(dx,r['route_input'][tag])
      iss[tag]=a,alt,flag,dx
     for name,(a,b1) in r['plan'].items():
      if name=='old_once':assert b1 is None and r['oldlock']==r['keep'][name]==(a if y1[a][1]>0 else -1);continue
      if name in ('old_repeat','new_empirical'):assert b1==a and r['keep'][name]==(a if y1[a][1]+y2[a][1]>0 else -1);continue
      tag=(name.split('_')[0] if ph=='trial' else 'end' if name=='end_only' else 'full');aa,al,flag,dx=iss[tag];assert a==aa
      if ph=='trial':assert b1==(aa if name.endswith('_R') else al)
      else:
       rep={'repeat':True,'switch':False,'coin':r['coin'],'constant':pol[k+'_full_dy']>=0,'adaptive':flag>=0,'end_only':flag>=0}[name];assert b1==(aa if rep else al)
      hv=h0+[(a,y1[a]),(b1,y2[b1])];val2=vv[:,1]+cs.phi(hv,tag=='full')@pol[k+'_'+tag+'_read_w'];ss=r['sco'][name]
      for jj in set([a,b1]):ck(val2[jj],ss[str(jj)])
      win=keep(val2,[a,b1]);assert win==r['keep'][name];branchvals[name]=Y[win] if win!=-1 else 0.
     if ph=='trial':
      for tag in rbs:
       delta=branchvals[tag+'_R']-branchvals[tag+'_S'];ck(delta,r['credit'][tag]);rts[tag].append((iss[tag][3][None,:],np.array([delta]),np.ones(1)));past[k+'_'+tag+'_dy']+=delta;past[k+'_'+tag+'_nr']+=1
       tech[k+tag]['Rbetter']+=int(delta>0);tech[k+tag]['Sbetter']+=int(delta<0);tech[k+tag]['tie']+=int(delta==0)
      continue
     assert r['plan']['old_repeat'][0]==r['plan']['old_once'][0]==r['oldnom'] and r['plan']['new_empirical'][0]==r['plan']['repeat'][0]
     one={key:meter(r,Y,G,B,(st0[q],st1,st2),key) for key in r['plan']}
     for key,v in one.items():metrics[key].update(v);metrics[k+':'+key].update(v)
     for l,rhs in COMPS:
      aa,bb=one[l],one[rhs];d0=aa['gain']-bb['gain'];pref=comp[l+'-'+rhs];pref['n']+=1;pref['gain']+=d0;pref['goal']+=aa['goal']-bb['goal'];pref['win']+=int(d0>0);pref['loss']+=int(d0<0);pref['tie']+=int(d0==0);pref['first_hit']+=aa['first_hit']-bb['first_hit'];pref['help']+=aa['help']-bb['help'];pref['harm']+=aa['harm']-bb['harm']
     rep=one['repeat']['gain'];sw=one['switch']['gain'];act=one['adaptive']['gain'];glob=one['constant']['gain'];adv=rep-sw;best=max(rep,sw);flag=iss['full'][2]
     router.update(n=1,repeat_better=int(adv>0),switch_better=int(adv<0),tie=int(adv==0),decisive_correct=int(adv!=0 and act==best),global_correct=int(adv!=0 and glob==best),avg_diff=adv,score_sum=flag,
                   adapt_minus_exact_coin=act-(rep+sw)/2,headroom_above_fixed=best-glob,regret_to_best=best-act,mean_square=(flag-adv)**2)
     a0=r['aa']['full'];al=r['alt']['full'];flags['diag_changed_state']+=y0[q][0]==3;flags['first_positive']+=y1[a0][1]>0;flags['first_zero']+=y1[a0][1]==0;flags['first_negative']+=y1[a0][1]<0
     for desc,vv2 in [('learn',np.array(r['rank_before_first']['full'])),('end',np.array(r['rank_before_first']['end'])),('old',legacy)]:
      flags[desc+'_mse']+=float(np.mean((vv2-Y)**2))
    for tag in rbs:
     if ph=='practice':matrix_updates(stats[k,tag,'read'],rbs[tag])
     elif ph=='trial':matrix_updates(stats[k,tag,'route'],rts[tag])
  assert phy==Counter(meta['native'][ph]);counts[ph]=dict(n,waves=meta['counts'][ph]['waves']);assert counts[ph]==meta['counts'][ph];physical[ph]=phy
 for k in 'UT':
  for tag in ('full','end'):
   for kind in ('read','route'):
    a,b,size=stats[k,tag,kind];pre=k+'_'+tag+'_'+kind+'_';ck(a,pol[pre+'A']);ck(b,pol[pre+'b']);ck(np.linalg.solve(a,b),pol[pre+'w']);ck(size,pol[pre+'total'])
   for suffix in ('_dy','_nr'):
    key=k+'_'+tag+suffix;ck(past[key],pol[key])
 return dict(i=i,seconds=meta['seconds'],counts=counts,physical=physical,screen=meta['screen'],roles=metrics,pairs=comp,router=router,training_routes=tech,flags=flags,initial_steps=steps0,raw_digest=checksum.hexdigest())
def main():
 out=P/sys.argv[1];target=P/sys.argv[2];target.mkdir();st=j(out/'start.json');ed=j(out/'exit.json');assert ed['complete'];paths=[P/'PROTOCOL.md',P/'run408.py',P/'decision408.py',S/'train407.py',S/'learner407.py'];assert all(sha(p)==st['sha'][p.name] for p in paths)
 with ProcessPoolExecutor(min(len(st['sources']),8)) as ex:rr=list(ex.map(run,[(out,i) for i in st['sources']]))
 roles=defaultdict(Counter);comps=defaultdict(Counter);counts=defaultdict(Counter);nat=defaultdict(Counter);scr=defaultdict(Counter);tech=Counter();router=Counter();flags=Counter();ini=Counter()
 for row in rr:
  for group,key in [(roles,'roles'),(comps,'pairs'),(counts,'counts'),(nat,'physical'),(scr,'screen')]:
   for n,v in row[key].items():group[n].update(v)
  router.update(row['router']);flags.update(row['flags']);ini.update(row['initial_steps'])
  for k,kd in row['training_routes'].items():
   if k.endswith('full'):tech.update(kd)
 write(target/'sources.json',rr);res=dict(counts=counts,native=nat,screen=scr,role_total=roles,role_means={k:{l:t/v['n'] for l,t in v.items() if l!='n'} for k,v in roles.items()},comparisons=comps,router=router,training_routes=tech,diagnostics=flags,initial_steps=ini,wall=ed['wall'])
 write(target/'summary.json',res);print(json.dumps(dict(counts=counts,router=router,nomination=comps['new_empirical-old_repeat'],adaptive_vs_constant=comps['adaptive-constant'])))
if __name__=='__main__':main()

