"""Account for all paid physical trials and seal-then-judge on saved traces only."""
from exam418 import *
from extract418 import fresh
from extract417 import basecheck,verify_trip
from audit416 import frames
def worker(arg):
 i,out,wire=arg;N=base_net();md,_=front(i);net=actor(wire);parent=TestValue(selected416(False));ct=Counter();phy=Counter();cost=Counter();items=[]
 train=F/('wire_practice' if wire else 'practice1')/f'data_{i}.npz'
 with np.load(train) as z:oldids=set(z['id'].tolist())
 for w in range(1 if wire else 8):
  for k in 'UT':
   fd=out/'capture'/str(i)/f'window_{w}_{k}';R,M,ms,pc=frames(fd,k);phy.update(pc);dd=read(fd/'records.json');rows,ts=dd['rows'],dd['tickets'];locks=read(fd/'locked.json');seen={};hist={};cards={};paid={};refpaid={};arrival={};led={};markers={};reg=Registry(parent,418261+1727099*i+98123*w+1201*(k=='T'));issued={};received={};codes={};counts=Counter();last={};roll=[];seal=None;gslots=Counter()
   permitted=[]
   for half in (0,1):
    wi=2*w+half;dp=out/'capture'/str(i)/f'{wi:03d}_blind'
    with np.load(dp/'public_before.npz') as z:
     n=5 if wire else 8;hs=rng18(i,k,wi,wire,True).permutation(np.flatnonzero(z[k+'_reach']))[:4*n];permitted.extend((4*half+j//n,f'{wi}:{h}',int(z[k+'_ids'][h])) for j,h in enumerate(hs))
   for line,fr in ms:
    tag,*args=fr
    if tag=='arrive18':
     b,u=args;r=rows[u];wi,h=map(int,u.split(':'));assert permitted[len(arrival)]==(b,u,r['rt']) and r['rt'] not in oldids and h==r['h'];arrival[u]=b;bt=basecheck(R[wi],M[wi],k,r,N);ct.update(ordinary=1,failed=r['failed']);aa,ai=R[wi][k,r['first'][0]];rf,ri=R[wi][k,r['first'][1]];assert ri<line;cost['ordinary_steps']+=steps(aa)+steps(rf)
     if bt is None:assert u not in locks and 'tours' not in r;continue
     ps,cx,x,ik,basecost=bt;cost['base_diagnostic_steps']+=basecost;cost['base_tickets']+=3;inc=int(r['base']>=0);rt,px,c=pack(r,cx,x,ps);cards[u]=dict(b=b,inc=inc,stats=c,bundle=net.prepare(rt,px,c,inc),ps=ps,old=None if inc else oldcard(u,b,r,cx,x,ps),tar=targets(r));assert ik<line and Context(aa[9],r['g'],r['opts'],*md[k]).q==r['q'];ct.update(eligible=1,supported=inc,opened=1-inc);led[u]=[]
    elif tag=='register18':
     b,u,inc,tar=args;c=cards[u];assert c['b']==b and c['inc']==inc and c['tar']==tar
     if not inc:reg.register(c['old'])
    elif tag=='cap18':
     b,cap=args;assert cap==reg.allowance(b);markers[b]=cap
    elif tag=='issue18':
     no,a,u,b,slot,d,s,p,paper=args;assert u in cards and no==len(issued);tt=ts[no];r=rows[u];c=cards[u];wi,h=map(int,u.split(':'));assert c['tar'][s]==p;H=hist.get((a,u),hist.get(('common',u),[]) if a in ('optional','random') else []);assert len(H)==d and s in (0,1) and d in (0,1)
     if a in ('old','new','fill','fresh'):
      assert c['inc']==0 and c['b']<b and last.get((a,u),-1)!=b and gslots[a]==slot and slot<markers[b];last[a,u]=b;gslots[a]+=1
      if a=='fresh':assert d==0
     if a=='old':
      vv=reg.grant('learn',b,slot);assert vv['uid']==u and vv['side']==s and vv['depth']==d
     v=net.view(c['bundle'],c['inc'],H);cc=cert(v,s)
     for key in cc:np.testing.assert_allclose(cc[key],paper[key],rtol=2e-6,atol=2e-8)
     if a in ('new','fill','fresh','common','optional','random'):assert s==int(np.argmax(paper['bids']))
     if a in ('new','optional'):assert paper['bids'][s]>0
     assert tt=={**tt,**dict(no=no,group=a,u=u,b=b,slot=slot,dep=d,s=s,p=p,pre=paper)};issued[no]=(line,H)
    elif tag=='observed18':
     no,code,decision,emp=args;tt=ts[no];u,a,s,d,p=tuple(tt[n] for n in ('u','group','s','dep','p'));wi,h=map(int,u.split(':'));rr=R[wi];c=cards[u];r=rows[u];il,H=issued[no];key=(u,d,p);z=r['tours'][f'{3+d}:{p}']
     if key not in paid:
      baseids=tuple(z['ids'][:2]);bkey=u,d;first=refpaid.setdefault(bkey,(il,baseids));assert first[1]==baseids and il<rr[k,z['ids'][2][str(p)]][1]<line;paid[key]=verify_trip(rr,k,r,z,c['ps'],3+d,first[0],line,'paid18')[p]
     else:assert rr[k,z['ids'][2][str(p)]][1]<il
     assert il<line and no==len(received);y=rec(z,p);e=entry(z,p,'event');oo=int(sym(np.r_[y,e[:8]]));HH=H+[(s,oo)];v=net.view(c['bundle'],c['inc'],HH);assert code==oo==tt['receipt'] and DU[oo]==tt['terminal']==y[1] and decision==tt['pre']['route'][oo]==tt['decision']==int(v['old'][0]) and emp==tt['emp']==empirical(c['stats'],c['inc'],HH);np.testing.assert_allclose(v['v'][0],tt['v'],rtol=2e-6,atol=2e-8);hist[a,u]=HH
     if a=='old':assert reg.pay('learn',tt['b'],tt['slot'],u,s,y)==emp
     row={key:tt[key] for key in ('group','b','slot','s','dep','receipt','terminal','decision','emp','v')};row.update(steps=paid[key],old=tt['pre']['old'],mask=tt['pre']['pending'],prior=tt['pre']['v'],bid=tt['pre']['bids'][s],info=tt['pre']['info'][s],pobs=tt['pre']['mass'][oo]);led[u].append(row);received[no]=line
     m0=np.array(tt['pre']['mass']);m1=v['M'][0,s];row.update(bad_prior=float(m0[:2].sum()),bad_post=float(m1[:2].sum()),good_prior=float(m0[6:].sum()),good_post=float(m1[6:].sum()),flip_forecast=float(m0[np.asarray(tt['pre']['route'])!=tt['pre']['pending']].sum()))
    elif tag=='running18':
     lim=args[0];b,cap,*got=lim;assert cap==markers[b] and got==[gslots[a] for a in ('old','new','fill','fresh')] and got[0]==got[2]==cap and 0<=got[1]==got[3]<=cap;roll.append(lim)
    elif tag=='optional18':
     inc,opts=args;us=[u for u,c in cards.items() if c['inc']==inc];vv={u:net.view(cards[u]['bundle'],inc,hist['common',u])['bid'][0] for u in us};rr=np.random.default_rng(4180371+29189*i+71*w+1151*(k=='T')+inc);order=sorted((u for u in us if max(vv[u])>0),key=lambda u:-max(vv[u]))[:len(us)//4]
     for uu in us:cards[uu]['second_bid']=vv[uu].tolist();cards[uu]['stratum_quota']=len(us)//4
     assert opts==dd['order'][str(inc)]==dict(eligible=len(us),quota=len(us)//4,selected=order,random=[us[ix] for ix in rr.permutation(len(us))[:len(order)]])
    elif tag=='seal18':
     assert args[0]==locks and set(locks)==set(cards) and len(issued)==len(received)==len(ts);seal=line
   assert list(arrival)==[u for _,u,_ in permitted] and roll==dd['limits'] and seal is not None
   ct.update(v416_tickets=gslots['old'],active_tickets=gslots['new'],fill_tickets=gslots['fill'],distinct_tickets=gslots['fresh'])
   for u,c in cards.items():
    r=rows[u];evs=led[u];wi,_=map(int,u.split(':'));inc=c['inc'];lk=locks[u];tar=c['tar'];base=0 if inc else -1;check={'base':base}
    if not inc:check.update({aa:base for aa in ('old','old_net','new','new_mask','new_mean','fill','fresh')})
    for e in evs:
     a=e['group'];d=e['decision'];emp=e['emp']
     if a=='old':check.update(old=emp,old_net=d)
     elif a=='new':check.update(new=d,new_mask=e['mask'],new_mean=emp)
     elif a=='common':check.update(stop=d,stop_mean=emp,optional=d,optional_mask=d,optional_mean=emp,random=d)
     elif a=='optional':check.update(optional=d,optional_mask=e['mask'],optional_mean=emp)
     else:check[a]=d
    assert lk==check and len(r['held'])==16 and len([e for e in evs if e['group']=='common'])==1;ys=np.array([fresh(R[wi],k,r,ids,c['ps'],t,seal,'held18') for t,ids in enumerate(r['held'],10)]);items.append(dict(i=i,k=k,w=w,u=u,rt=r['rt'],inc=inc,tar=tar,second_bids=c['second_bid'],window_stratum_quota=c['stratum_quota'],locks=lk,events=evs,Y16=ys.sum(0).tolist(),future_good=(ys>0).sum(0).tolist(),future_bad=(ys<0).sum(0).tolist(),halves=[ys[:8].sum(0).tolist(),ys[8:].sum(0).tolist()]))
 outp=out/'stored'/f'{i}.json.gz'
 with gzip.open(outp,'xt',encoding='utf8',compresslevel=1) as o:o.write(encode_json(items))
 return dict(i=i,counts=ct,physical=phy,cost=cost,shard=sha(outp))
if __name__=='__main__':
 o=F/sys.argv[1];s=read(o/'start.json');ex=read(o/'exit.json');assert ex['complete'] and all(sha(F/n)==v for n,v in s['versions'].items());(o/'stored').mkdir(exist_ok=True)
 with ProcessPoolExecutor(len(s['ids'])) as pool:rs=list(pool.map(worker,[(i,o,s['wire']) for i in s['ids']]))
 for a,b in zip(rs,ex['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(o/'audit.json',dict(complete=True,workers=rs));print('reconstructed',[(r['i'],r['counts']['eligible']) for r in rs])

