"""Reconstruct raw simulator returns, observed process, legal credit & every ticket in chronological order."""
from infra412 import *
from memory412 import *
from audit410 import trip
from collections import defaultdict
import hashlib
def load(dp):
 raw={};ms={};ns=Counter()
 with gzip.open(dp/'native.jsonl.gz','rb') as f:
  for i,line in enumerate(f):
   a=json.loads(line);k,stage,tag,h=a[:4]
   if tag in ('episode','ref','edit'):
    assert (k,h) not in raw;raw[k,h]=a,i;ns.update(episodes=1,steps=nsteps(a),refs=int(tag=='ref'),conditional_edits=int(tag=='edit'))
   elif tag in ('issue_B','slate','q412','s412','allocate412','local_lock412','final412','train412','retain412'):
    assert (k,h,tag) not in ms;ms[k,h,tag]=(a,i)
 assert ns==Counter(read(dp/'usage.json')['native']);return raw,ms,ns
def checkkeep(q,o,s,v,b,u):
 cand=[(q,o),(s,v),(b,u)]
 return max([(0.,-1)]+[(float(np.mean([a for j,a in cand if j==k])),k) for k in dict.fromkeys((s,b))],key=lambda a:a[0])[1]
def fpraw(raw,k,r,t,j,obs):
 b=raw[k,t['ids'][0]][0];e=raw[k,t['ids'][2][str(j)]][0];return fingerprint(b[9],e[12],r['opts'][j],obs)
def initial(k,r,raw,ms,md,w,online):
 h=r['h'];rt=r['rt'];b,bi=raw[k,r['first'][0]];rf,ri=raw[k,r['first'][1]];assert ms[k,h,'issue_B'][1]<min(bi,ri) and b[4:6]==rf[4:6]==[h,-1] and r['failed']==(not bool(b[8]&r['g']))
 if 'q' not in r:
  assert all((k,h,t) not in ms for t in ('slate','q412','s412','allocate412','train412'));return None
 sl,tt=ms[k,h,'slate'];(mq,tq),(ma,ts),(mk,ta)=[ms[k,h,t] for t in ('q412','s412','allocate412' if online else 'train412')];assert max(bi,ri)<tt<tq<ts<ta and sl[4]==r['opts'] and len(set(map(tuple,r['opts'])))==6
 assert all(i>=4 and b[10][i]==src and src!=dst for i,src,dst in r['opts'])
 ct=Context(b[9],r['g'],r['opts'],*md);q=ct.q;assert q==r['q']==mq[4] and rt not in ct.sc.ids
 f,c0=trip(raw,k,r,r['first_test'],0,tq,ts,'probe');o=f[q];s,_=ct.first(o);v,c1=trip(raw,k,r,r['second_test'],1,ts,ta,'second');y=v[s];assert set(f)=={q} and set(v)=={s} and s==ma[4]==r['s']
 cs=Question(ct,o,y);sc=cs.score(w,'full');b0=cs.pick(sc);assert b0==r['b0'];p=pack_public(ct,sc,b0,o,y);return p,f[q],v[s],c0[q]+c1[s],fpraw(raw,k,r,r['first_test'],q,o),fpraw(raw,k,r,r['second_test'],s,y),mk,ta
def test_practice(arg):
 i,out,wire=arg;md,w=front(i);C=Counter();steps=Counter();seen=set();te=Counter()
 for dp in sorted((out/'capture'/str(i)).glob('*_practice')):
  raw,ms,cc=load(dp);steps.update(cc)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    res=initial(k,r,raw,ms,md[k],w,False);h=r['h'];rt=r['rt'];assert (k,rt) not in seen;seen.add((k,rt));lo=(146141200000 if wire else 141141200000);assert lo<=rt<lo+100000000
    C.update(ordinary=1,fail=int(r['failed']),usable=int(bool(res)))
    if not res:continue
    p,o,y,c,fp0,fp1,mark,ta=res;b=p['b0'];assert mark[4:]==[b,list(range(6))]
    z,tl=ms[k,h,'retain412'];xx,_=trip(raw,k,r,r['third'],2,ta,tl,'third_live');kk=checkkeep(p['q'],o[1],p['s'],y[1],b,xx[b][1]);assert z[4]==kk==r['keep'] and r['b']==b
    yy,_=trip(raw,k,r,r['extra'],3,tl,10**15,'teaching_branch');assert set(xx)==set(yy)==set(range(6));f=[]
    for t,branch in enumerate(r['future'],4):
     vv,_=trip(raw,k,r,branch,t,tl,10**15,'teaching_visits');assert set(vv)==set(range(6));f.append([vv[j][1] for j in range(6)])
    assert len(f)==4;ms0=pending(p,b,kk,rt,[(p['q'],o,fp0),(p['s'],y,fp1),(b,xx[b],fpraw(raw,k,r,r['third'],b,xx[b]))]);te.update(pending_original_cases=int(bool(ms0)),pending_entries=len(ms0),recheck_positive=sum(yy[d['j']][1]>0 for d in ms0))
 meta=next(x for x in read(out/'exit.json')['workers'] if x['i']==i);assert C==Counter(meta['n']) and steps==Counter(meta['cost']);return dict(i=i,counts=C,native=steps,teacher=te)
def val(y,k):return float(y[k]) if k>=0 else 0.
def assess(arg):
 i,out,wire=arg;md,w=front(i);man=read(out/'start.json');train=P/man['train'];assert sha(train/'freeze.npz')==man['weights'];zf=np.load(train/'freeze.npz',allow_pickle=False);W={x:zf[x] for x in zf.files};zf.close()
 C=Counter();cost=Counter();seen=set();M=defaultdict(Counter);pairs=defaultdict(Counter);flow=Counter();examples={};cal=Counter();roots=[];sums=defaultdict(Counter);episodes=[]
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  raw,ms,cc=load(dp);cost.update(cc)
  for k in 'UT':
   seal,tseal=ms[k,-1,'final412'];items=read(dp/(k+'_cases.json'));expected={};ticks=defaultdict(Counter);anchors={};pool=[];prev=None;ix=0;outrows=[];checks=[]
   for r in items:
    h=r['h'];rt=r['rt'];lo=(147141200000 if wire else 142141200000);assert lo<=rt<lo+100000000 and (k,rt) not in seen;seen.add((k,rt))
    z=initial(k,r,raw,ms,md[k],w,True);C.update(ordinary=1,fail=int(r['failed']),eligible=int(bool(z)))
    if not z:continue
    p,o,y,c,fp0,fp1,mk,ta=z;slot=ix%6;ix+=1;kind='anchor' if slot<4 else 'receiver' if slot==4 else 'payer';assert r['kind']==kind and r['slot']==slot and mk[4:]==[slot,rt,r['last'],r['plan']]
    lock,tl=ms[k,h,'local_lock412'];assert tl<tseal;xx,c2=trip(raw,k,r,r['third'],2,ta,tl,'local_third');q,s,b=p['q'],p['s'],p['b0'];last={n:b for n in ALL};zmark=r['plan']
    if slot==0:pool=[];anchors={};prev=None
    if slot==4:
     ls=links(pool,p);ii=zmark['perm'];assert sorted(ii)==list(range(len(ls)));idx,ps=choose(p,ls,W,ii);last={n:b if j<0 else ls[j]['j'] for n,j in idx.items()};alink=[[l['mem']['seq'],l['mem']['j'],l['j']] for l in ls];assert alink==zmark['links'] and idx==zmark['choice']
     for plan,saved in zip(ps,zmark['forecasts']):
      for x,y0 in zip([plan['score'],plan['ind'],plan['receiver'],plan['direct'],plan['pre'],plan['old'],plan['recv_pos'],plan['recv_only']],saved):np.testing.assert_allclose(x,y0,atol=1e-11)
     flow.update(receivers=1,receivers_ready=int(bool(ls)),multiple=int(len(ls)>1),links_offered=len(ls),distinct_receiver_edits=len({l['j'] for l in ls}))
     for n,j in idx.items():
      if j<0:continue
      l=ls[j];M[n].update(links=1,changed_B=int(last[n]!=b),exact_transfer=int(np.array_equal(l['mem']['opt'],p['opts'][l['j']])),positive_Breceipt=int(xx[last[n]][1]>0),neutral_Breceipt=int(xx[last[n]][1]==0))
     prev=ls,idx,ps,{j:fpraw(raw,k,r,r['third'],j,v) for j,v in xx.items()},r
    if slot==5:
     ls,idx,ps,bfp,rb=prev;use,price,fc=funding(p,ls,idx,ps,bfp,W);targets={n:[ls[idx[n]]['mem']['seq'],ls[idx[n]]['mem']['j']] if use[n] else None for n in ALL}
     assert zmark['return_to']==targets and zmark['recipient']==rb['rt'] and np.isclose(zmark['price'],price);assert set(fc)==set(zmark['donor_prepost'])
     for n in fc:np.testing.assert_allclose(fc[n],zmark['donor_prepost'][n],atol=1e-11)
     last={n:-1 if use[n] else b for n in ALL};flow.update(complete_groups=1,return_changed_by_receipt=int(use['full']!=use['pre']),both_return=int(use['full'] and use['pre']))
     assert set(map(int,r['returns']))=={addr[0] for addr in targets.values() if addr is not None}
     for rid,t in r['returns'].items():
      dr=int(rid);old=anchors[dr];yy,c3=trip(raw,k,old,t,3,ta,tl,'return_old');assert set(yy)=={addr[1] for addr in targets.values() if addr is not None and addr[0]==dr}
      for n,addr in targets.items():
       if addr is None or addr[0]!=dr:continue
       j=addr[1];assert expected[dr][n]==-1 and j in old['pending'] and dr!=rt and dr!=rb['rt'];demo=int(yy[j][1]>0);expected[dr][n]=j if demo else -1
       ticks[rt][n]+=c3[j];M[n].update(returned=1,return_positive=demo,return_zero=int(yy[j][1]==0),return_negative=int(yy[j][1]<0))
       if n=='full':
        cal.update(n=1,hit=demo,pre_brier=(demo-fc[n][2])**2,post_brier=(demo-fc[n][3])**2)
       checks.append(dict(n=n,orig=dr,j=j,B=rb['rt'],payer=rt,receiver_j=rb['last'][n],third=rb['third']['y'][str(rb['last'][n])],old_retry=yy[j],old_opt=old['opts'][j],new_opt=rb['opts'][rb['last'][n]],price=price,forecast=fc.get(n)))
    assert set(xx)=={j for j in last.values() if j>=0} and r['last']==last
    initialK={n:(checkkeep(q,o[1],s,y[1],j,xx[j][1]) if j>=0 else s if y[1]+int(q==s)*o[1]>0 else -1) for n,j in last.items()};assert initialK==r['initial']==lock[4];expected[rt]=dict(initialK)
    for n,j in last.items():
     ticks[rt][n]+=c+(c2[j] if j>=0 else 0);M[n].update(tickets=3)
    if kind=='anchor':
     mem=pending(p,b,initialK['v411'],rt,[(q,o,fp0),(s,y,fp1),(b,xx[b],fpraw(raw,k,r,r['third'],b,xx[b]))]);assert r['pending']==[d['j'] for d in mem];anchors[rt]=r;pool.extend(mem);flow.update(anchors=1,unresolved_cases=int(bool(mem)),unresolved_entries=len(mem))
    if kind=='payer':assert lock[5]=={str(dr):expected[dr] for dr in anchors}
    outrows.append(r)
   assert seal[4]==[[a['h'],a['rt'],expected[a['rt']]] for a in outrows];performance={};means={}
   for a in outrows:
    h=a['h'];rt=a['rt'];assert a['final']==expected[rt];Y=[];G=[]
    for j,t in enumerate(a['future'],4):
     y,_=trip(raw,k,a,t,j,tseal,10**15,'independent_visits');assert set(y)==set(range(6));Y.append([y[ii][1] for ii in range(6)]);G.append([y[ii][2] for ii in range(6)])
    assert len(Y)==8;Y=np.mean(Y,0);gg=np.mean(G,0);gb=np.mean([t['base'][0] for t in a['future']]);means[rt]=Y;u={n:val(Y,j) for n,j in a['final'].items()};performance[rt]=u;stage=a['kind'];base=u['v411']
    for n,j in a['final'].items():
     v=u[n];m=M[n];m.update(n=1,u=v,good=int(v>0),harm=int(v<0),flat_kept=int(j>=0 and v==0),goal=gb+val(gg,j),steps=ticks[rt][n]);m['delta_'+stage]+=v-base;m['n_'+stage]+=1;m['new_good_'+stage]+=int(v>0 and base<=0);m['lost_good_'+stage]+=int(v<=0 and base>0);m['new_harm_'+stage]+=int(v<0 and base>=0);m['avoided_harm_'+stage]+=int(v>=0 and base<0)
     if n!='full':
      d=u['full']-v;pairs[n].update(d=d,w=int(d>0),l=int(d<0),t=int(d==0),extra_good=int(u['full']>0 and v<=0),lost_good=int(u['full']<=0 and v>0))
    roots.append((a['kind'],u['full']-base))
   for x in checks:
    n=x['n'];rt=x['orig'];Y=means[rt][x['j']];v=performance[rt][n];M[n].update(beneficial_return_target=int(Y>0),harmful_return_target=int(Y<0),rescued=int(v>0),wrongly_saved=int(v<0),neutral_saved=int(v==0 and x['old_retry'][1]>0))
    if n=='full':
     x.update(i=i,k=k,old_held=float(Y),receiver_delta=performance[x['B']][n]-performance[x['B']]['v411'],payer_delta=performance[x['payer']][n]-performance[x['payer']]['v411']);tag='saved' if v>0 else 'wrong' if v<0 else 'positive_not_saved' if Y>0 else 'ordinary'
     if tag not in examples:examples[tag]=x
   for n in ALL:assert sum(ticks[a['rt']][n]>0 for a in outrows)==len(outrows)
 rr=next(a for a in read(out/'exit.json')['workers'] if a['i']==i);assert C==Counter(rr['n']) and cost==Counter(rr['cost'])
 for n,m in M.items():assert m['tickets']==3*C['eligible'] and abs(sum(m['delta_'+a] for a in ('anchor','payer','receiver'))-(m['u']-M['v411']['u']))<1e-10
 assert M['random']['returned']==M['full']['returned'] and M['random']['links']==M['full']['links']
 return dict(i=i,counts=C,cost=cost,flow=flow,arm=M,pair=pairs,cal=cal,examples=examples)
def main():
 mode,part,name=sys.argv[1:4];out=P/name;assert read(out/'exit.json')['complete'] and read(out/'start.json')['mode']==mode
 work=test_practice if part=='practice' else assess
 with ProcessPoolExecutor(len(modes(mode))) as ex:rr=list(ex.map(work,[(i,out,mode=='wire') for i in modes(mode)]))
 dump(out/'audited.json',dict(part=part,source=rr,sha=sha(Path(__file__)),new_trials=0));print([(v['i'],v['counts']) for v in rr])
if __name__=='__main__':main()
