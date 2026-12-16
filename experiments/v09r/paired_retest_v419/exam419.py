from source419 import *
from pair419 import Chooser,context,describe,side
def learned(wire):
 o=P19/('wire_fit' if wire else 'fit1');e=read(o/'exit.json');fs=[o/z['best']['path'] for z in e['runs']];assert e['complete'] and all(sha(f)==z['best']['sha'] for f,z in zip(fs,e['runs'])) and sha(o/'ridge.npz')==e['ridge']['sha'];return Chooser(fs,o/'ridge.npz')
def booking(M,ch,root,px,stats,inc,s):
 ctx=context(M,root,px,stats,inc);p,m,gg=ch.book(M,ctx,inc,s);return ctx,[p,m,gg]
def blindcommon(st,panels,k,i,w,wire,f,N,M,ch):
 c,S,lib,ip,e,l,md,L,old=st;rows={};cards={};boards=[];cnt=Counter()
 for half,z0 in enumerate(panels):
  wi=2*w+half;z=z0[k];E=make_board(S,c,k,z,lib,ip,e,l,'blind',wi,Lane(f,wi));boards.append(E);rg=rg19(i,k,wi,wire,True)
  for hh in rg.permutation(np.flatnonzero(z['reach']))[:(6 if wire else 32)]:
   h=int(hh);u=f'{wi}:{h}';r,j=prim(E,L[k],z,h,old[k],rg,md[k],N);rows[u]=r;cnt.update(ordinary=1,failed=r['failed']);obs_marker(f,'arrive19',u)
   if j is None:continue
   cx,x=encode(j.tr,r['g'],j.opts,j.ps);root,px,stats=pack(r,cx,x,j.ps);tar=targets(r);inc=int(r['base']>=0);bu=M.prepare(root,px,stats,inc);v0=M.view(bu,inc,[]);s=int(v0['bid'][0].argmax());obs_marker(f,'first19',u,s,tar[s],v0['bid'][0].tolist())
   ctx,book=booking(M,ch,root,px,stats,inc,s);obs_marker(f,'book19',u,s,book)
   E.stage='common19';q=actual(j,3,[tar[s]]);o=token(q,tar[s]);v=M.view(bu,inc,[(s,o)]);bid=v['bid'][0].tolist();r.update(common19=q,side19=s,obs19=o,bid19=bid,stop19=int(v['old'][0]),book19=book);obs_marker(f,'state19',u,o,bid,r['stop19'])
   cards[u]=dict(job=j,inc=inc,tar=tar,s=s,o=o,bids=bid,ctx=ctx,book=book,old=None if inc else oldcard(u,0,r,cx,x,j.ps));cnt.update(eligible=1,supported=inc,opened=1-inc)
 gr={}
 for inc in (0,1):
  us=[u for u,d in cards.items() if d['inc']==inc];ss=sorted((u for u in us if max(cards[u]['bids'])>0),key=lambda u:-max(cards[u]['bids']))[:len(us)//4];gr[str(inc)]=ss;cnt['funded'+str(inc)]+=len(ss)
 obs_marker(f,'fund19',gr);return rows,cards,boards,cnt,gr
def term(M,ch,parent,c,r,coin):
 s,o,inc=c['s'],c['o'],c['inc'];d=describe(M,*c['ctx'],inc,s,o);gg,rr,pp,mm=ch.predict(d);old=float(d['oldgap'][0]);bs=float(gg[0]);rs=float(rr[0]);raw=float(d['raw'][0]);pick=dict(pair=int(side(bs,old,s)),ridge=int(side(rs,old,s)),v418=int(np.argmax(c['bids'])!=s),raw=int(side(raw,old,s)),repeat=0,switch=1,coin=int(coin),book=c['book'][0]);assert abs(c['book'][2][o]-bs)<2e-6
 if not inc:
  assert list(c['old']['pair'])==c['tar'];p=int(np.argmax(parent.score(c['old'],s,rec(r['common19'],c['tar'][s]))['g'][:,0]));pick['v416']=int(p!=s)
 return dict(picks=pick,gap=[bs,rs,old,raw,c['book'][1]],joint=pp[0].tolist(),moment=mm[0].tolist(),route=d['route'][0].tolist(),pre=d['pre'][0].tolist(),stop=int(d['stop'][0]))
def proposals(M,ch,parent,cs,rows,gr,i,k,w):
 out={}
 for h in (0,1):
  us=gr[str(h)];seed=41963011+i*528071+(k=='T')*851+w*1685317+h*12477;coin=np.random.default_rng(seed).integers(2,size=len(us));shuffle=np.random.default_rng(seed+77143).permutation(len(us))
  for u,t in zip(us,coin):out[u]=term(M,ch,parent,cs[u],rows[u],t)
  sw=[out[u]['picks']['pair'] for u in us]
  for u,ix in zip(us,shuffle):out[u]['picks']['match']=sw[ix]
 return out
def lock(p,obs):
 return {n:p['route'][s][obs[s]] for n,s in p['picks'].items()}
def worker(args):
 i,out,wire=args;st=world19(i,out,wire);N=base_net();M=oldactor(False);ch=learned(wire);parent=TestValue(selected416(False));ct=Counter();phy=Counter();start=time.monotonic()
 for w in range(1 if wire else 16):
  panels=panels19(st,w,'blind')
  for k in 'UT':
   dest=out/'capture'/str(i)/f'window_{w}_{k}';dest.mkdir()
   with gzip.open(dest/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,boards,n,gr=blindcommon(st,panels,k,i,w,wire,f,N,M,ch);ct.update(n);p=proposals(M,ch,parent,cs,rows,gr,i,k,w);obs_marker(f,'propose19',p);locks={}
    for u,pp in p.items():
     r=rows[u];c=cs[u];s=c['s'];ta=c['tar'];j=c['job'];j.E.stage='exam_pair19';r['second19']=[];locks[u]=[]
     for t in range(4,8):
      z=actual(j,t,ta);r['second19'].append(z);ob=[token(z,ta[s]),token(z,ta[1-s])];v=lock(pp,ob);locks[u].append(v);obs_marker(f,'read19',u,t,ob,v)
    obs_marker(f,'seal19',locks)
    for u in p:
     c=cs[u];j=c['job'];j.E.stage='held19';rows[u]['held19']=[compact(actual(j,t,c['tar'])) for t in range(24,56)]
    obs_marker(f,'end19',len(p));dump(dest/'records.json',dict(rows=rows,funded=gr,proposals=p,locks=locks));ct.update(actual_pair_wholes=8*len(p),held_wholes=64*len(p));[phy.update(E.ct) for E in boards]
 return dict(i=i,windows=1 if wire else 16,wall=time.monotonic()-start,counts=ct,physical=phy)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=P19/('wire_exam' if wire else 'exam1');fit=P19/('wire_fit' if wire else 'fit1');ids=[0] if wire else list(range(8))
 if not wire:assert read(P19/'wire_exam'/'audit.json')['complete']
 begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,fit=sha(fit/'exit.json'),versions={n:sha(P19/n) for n in ('PROTOCOL.md','MODEL.md','source419.py','pair419.py','exam419.py','audit419.py')}))
 with ProcessPoolExecutor(len(ids)) as p:rr=list(p.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rr));print([(q['i'],q['counts']) for q in rr])

