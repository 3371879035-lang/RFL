"""Stored-only reconstruction. No simulator, retraining, extra trials or re-selection."""
from exam416 import public,selected,Registry,AR,encode_json,TestValue,base_net,read,sha,P,dump,np,Counter,ProcessPoolExecutor,time,json,gzip,serial,Context,front
from extract416 import check_tour,basecheck
from shared416 import rng
from card416 import rec,entry
from raw414 import steps
def frames(folder,k):
 R={};M={};ad=[];ct=Counter()
 with gzip.open(folder/'chronology.jsonl.gz','rt',encoding='utf8') as f:
  for ix,line in enumerate(f):
   fr=json.loads(line)
   if fr[0]=='m':ad.append((ix,fr[1:]));continue
   assert fr[0]=='n';w,a=fr[1:];assert a[0]==k;R.setdefault(w,{});M.setdefault(w,{})
   if a[2] in ('ref','episode','edit','whole'):
    sid=a[3];assert (k,sid) not in R[w];R[w][k,sid]=a,ix;ct.update(episodes=1,steps=steps(a))
    if a[2] in ('ref','edit','whole'):ct[{'ref':'refs','edit':'conditional_edits','whole':'whole_programs'}[a[2]]]+=1
   elif a[2] in ('issue_B','first414','nominate414','respond414','lock414'):
    key=(k,a[2],a[3]);assert key not in M[w];M[w][key]=a,ix
 return R,M,ad,ct
def worker(args):
 i,out,wire=args;N=base_net();md,_=front(i);net=TestValue(selected(wire));counts=Counter();physical=Counter();cost=Counter();arms={a:Counter() for a in ('base',*AR)};vs={a:Counter() for a in AR[1:]};cards_out=[];reads_out=[];op=Counter()
 for w in range(1 if wire else 8):
  for k in 'UT':
   fd=out/'capture'/str(i)/f'window_{w}_{k}';R,M,ad,phys=frames(fd,k);physical.update(phys);z=read(fd/'records.json');rows=z['rows'];rd=z['tours'];held=z['held'];reg=Registry(net,416993+9158101*i+239047*w+2917*(k=='T'));basis={};known=set();paid=0;lastb=-1;used={};current=None;seal=-1;locks=None;seenarr=[];nc=2 if wire else 8;batch={};slots={};arrtimes={};extra_steps={a:0 for a in AR}
   expected={};expected_rt={}
   for hf in range(2):
    wave=w*2+hf
    with np.load(out/'capture'/str(i)/f'{wave:03d}_blind'/'public_before.npz',allow_pickle=False) as pre:
     reachable=np.flatnonzero(pre[k+'_reach']);starts=rng(i,k,wave,wire,True).permutation(reachable)[:4*nc]
     for ib in range(4):
      b0=4*hf+ib;expected[b0]=[f'{wave}:{int(h)}' for h in starts[ib*nc:(ib+1)*nc]]
     expected_rt.update({f'{wave}:{int(h)}':int(pre[k+'_ids'][h]) for h in starts})
   for ix,ev in ad:
    tag,*v=ev
    if tag=='arrive':
     b,u=v;wave,h=map(int,u.split(':'));assert wave==2*w+b//4 and h==rows[u]['h'] and u not in arrtimes and not current and seal<0 and b==lastb+1;assert u==expected[b][batch.get(b,0)] and rows[u]['rt']==expected_rt[u];arrtimes[u]=ix;seenarr.append(u);batch[b]=batch.get(b,0)+1;r=rows[u];bt=basecheck(R[wave],M[wave],k,r,N);counts.update(ordinary=1,failed=r['failed'])
     a,ai=R[wave][k,r['first'][0]];rf,ri=R[wave][k,r['first'][1]];assert ri<ix
     cost.update(ordinary_steps=steps(a)+steps(rf))
     if bt:
      ps,cx,x,ik,bs=bt;assert ik<ix and r['q']==Context(a[9],r['g'],r['opts'],*md[k]).q;basis[u]=bt;cost.update(base_diagnostic_steps=bs,base_tickets=3);counts['eligible']+=1
    elif tag=='register':
     b,u=v;assert seenarr[-1]==u and rows[u]['base']==-1;ps,cx,x,*_=basis[u];reg.register(public(u,b,rows[u],cx,x,ps));counts['opened']+=1
    elif tag=='budget':
     b,start,end=v;assert b==lastb+1 and batch.get(b,0)==len(expected[b]) and start==paid and end==reg.allowance(b) and (lastb<0 or len(slots[lastb])==nlast*len(AR));slots[b]=[];nlast=end-start;paid=end;lastb=b
    elif tag=='grant':
     b,s,arm,pick,pr,shadow=v;assert seal<0 and current is None and b==lastb and s==paid-nlast+len(slots[b])//len(AR) and arm==AR[len(slots[b])%len(AR)];slots[b].append((s,arm));expect=reg.grant(arm,b,s);assert expect['uid']==pick['uid'] and expect['side']==pick['side'] and expect['depth']==pick['depth']
     for n in ('mu','g','change','pred','future','value'):np.testing.assert_allclose(expect[n],pick[n],rtol=1e-5,atol=1e-6)
     u=pick['uid'];assert pr==reg.choice(arm,u)
     if arm=='learn':
      sk=reg.grant(arm,b,s,True);assert shadow==[sk['uid'],sk['side']];arms[arm]['shadow_changed']+=shadow!=[u,pick['side']]
     else:assert shadow is None
     current=(ix,b,s,arm,u,pick['depth'],pick['side'])
    elif tag=='receipt':
     b,s,arm,u,key,reuse,y,after=v;ig,bb,ss,aa,uu,dep,side=current;assert (b,s,arm,u)==(bb,ss,aa,uu) and key==f'{dep}:{side}' and reuse==((u,key) in known);wave=int(u.split(':')[0]);j=reg.cards[u]['pair'][side];tour=rd[u][key];ps,_,_,il,_=basis[u];sp=check_tour(R[wave],k,rows[u],tour,ps,3+dep,il,ix,'revisit');actual=rec(tour,j);assert actual==y and set(sp)=={j};ei=R[wave][k,tour['ids'][2][str(j)]][1];assert (ei<ig if reuse else ig<ei<ix);known.add((u,key))
     prev=reg.choice(arm,u);assert reg.pay(arm,b,s,u,side,actual)==after;current=None;h=reg.hist[arm][u];birth=reg.cards[u]['birth'];ag=arms[arm];ag.update(tickets=1,extra_steps=sp[j],first_visit=dep==0,second_visit=dep==1,promote=prev<0<=after,withdraw=prev>=0>after,switch=after>=0 and prev>=0 and after!=prev,old_panel=b>=4 and birth<4,age=b-birth);ag['max_age']=max(ag.get('max_age',0),b-birth)
    elif tag=='save':
     b,sh=v;path=fd/'midpanel.json';assert b==3 and sh==sha(path) and reg.save()==path.read_text(encoding='utf8');reg=Registry.restore(net,path.read_text(encoding='utf8'))
    elif tag=='seal':
     assert seal<0 and lastb==7 and current is None and len(slots[7])==nlast*len(AR);seal=ix;locks=v[0];assert locks==read(fd/'locks.json');assert set(locks)==set(reg.cards)=={u for u in rows if rows[u].get('base')==-1}
     for u in reg.cards:
      for a in AR:
       j=reg.choice(a,u);assert locks[u][a]==(reg.cards[u]['pair'][j] if j>=0 else -1)
    elif tag=='end':
     assert seal<ix and v==[len(held),paid]
    else:raise ValueError(tag)
   assert set(rows)==set(seenarr) and len(rows)==sum(map(len,expected.values())) and set(held)==set(basis) and z['paid']==paid and len(slots)==8 and set(used)==set()
   assert all(len(slots[b])%len(AR)==0 for b in range(8)) and known=={(u,key) for u,x in rd.items() for key in x};counts['extra_per_arm']+=paid
   # Freeze choices before reading the held field. Rebuild every held observation and local feature from physical logs.
   for u,(ps,cx,x,il,bs) in basis.items():
    r=rows[u];wave=int(u.split(':')[0]);menu=reg.cards[u]['pair'] if u in reg.cards else [r['base']];tape=held[u];assert len(tape)==8
    for nt,t in enumerate(tape,8):assert set(check_tour(R[wave],k,r,t,ps,nt,seal,ad[-1][0],'held'))==set(menu)
    Y={j:np.array([entry(t,j) for t in tape],int) for j in menu}
    val=lambda j: int(Y[j][:,1].sum()) if j>=0 else 0
    goal=lambda j:int(Y[j][:,2].sum()) if j>=0 else 0
    jy={a:(locks[u][a] if u in reg.cards else r['base']) for a in AR};jy['base']=r['base'];A=val(jy['learn'])
    for a,j in jy.items():
     ag=arms[a];ag.update(net8=val(j),goal8=goal(j),good=val(j)>0,harm=val(j)<0,neutral=val(j)==0,kept=j>=0)
     if u in reg.cards:ag.update(open_net8=val(j),open_goal8=goal(j),open_good=val(j)>0,open_bad=val(j)<0,open_flat=j>=0 and val(j)==0,open_kept=j>=0)
     if a not in ('learn','base'):
      dv=A-val(j);vs[a].update(diff8=dv,goal8=goal(jy['learn'])-goal(j),better=dv>0,worse=dv<0,tie=dv==0)
    if u in reg.cards:
     us=[val(j) for j in menu];useful=max(us)>0;bad=min(us)<0;op.update(at_least_one_good=useful,at_least_one_bad=bad,both_flat=not any(us),mixed=useful and bad,last_batch=reg.cards[u]['birth']==7)
     for a in AR:arms[a]['missed_good']+=useful and val(jy[a])<=0
     ch=reg.cards[u];hh=reg.hist['learn'][u]
     if hh:
      first=hh[0];d=first['side'];v=first['y'];before=net.score(ch,d,None);after=net.score(ch,d,v);target=np.array(us)/8;prior=net.score(ch);mode='terminal' if v[1] or v[2] else ('local' if int(v[0])==3 else 'other')
      reads_out.append(dict(src=i,track=k,mode=mode,u=u,w=w,first=d,n=len(hh),mse_mask=float(np.square(before['mu']-target).mean()),mse_read=float(np.square(after['mu']-target).mean()),up=int((after['mu']>before['mu']).sum()),down=int((after['mu']<before['mu']).sum()),side_changed=int(after['g'][:,0].argmax()!=before['g'][:,0].argmax()),priority_shift=float(after['g'][:,0].max()-before['g'][:,0].max()),mean_move=float(np.abs(after['mu']-before['mu']).mean()),sel=first['new'],final=reg.choice('learn',u),ys=us,act=[h['side'] for h in hh],seen=[h['y'][:3] for h in hh]))
    cards_out.append(dict(src=i,w=w,k=k,id=u,rt=r['rt'],open=u in reg.cards,base=r['base'],net8={a:val(j) for a,j in jy.items()},goal8={a:goal(j) for a,j in jy.items()}))
   assert all(sum(map(len,reg.hist[a].values()))==paid for a in AR)
 outdir=out/'stored';dump(outdir/f'{i}.json',dict(rows=cards_out,changes=reads_out));return dict(i=i,counts=counts,physical=physical,cost=cost,arms=arms,vs=vs,op=op)
if __name__=='__main__':
 out=P/__import__('sys').argv[1];h=read(out/'start.json');old=read(out/'exit.json');assert old['complete'] and all(sha(P/n)==v for n,v in h['sources'].items());assert sha(selected(h['wire']))==h['weights'];(out/'stored').mkdir(exist_ok=True)
 with ProcessPoolExecutor(len(h['ids'])) as ex:rr=list(ex.map(worker,[(i,out,h['wire']) for i in h['ids']]))
 for a,b in zip(rr,old['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(out/'audit.json',dict(complete=True,sources=rr,stored={p.name:sha(p) for p in sorted((out/'stored').glob('*.json'))}));print('stored raw chronology matched:',[(r['counts']['eligible'],r['counts']['extra_per_arm']) for r in rr])

