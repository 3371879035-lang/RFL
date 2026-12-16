from source418 import *
from actor418 import Model,sym,DU
from exam416 import public as oldcard
def actor(wire):
 o=F/('wire_fit' if wire else 'fit1');ex=read(o/'exit.json');fs=[o/r['best']['path'] for r in ex['folds']];assert all(sha(p)==d['best']['sha'] for p,d in zip(fs,ex['folds'])) and sha(o/'critic.npz')==ex['critic_sha'];return Model(weights417(False),fs,o/'critic.npz')
def empirical(c,inc,H):
 if not H:return 0 if inc else -1
 cc=np.asarray(c,int).copy();prev=0 if inc else -1;seen=set([0] if inc else [])
 for s,o in H:
  cc[s]+=[1,int(DU[o])];seen.add(s);pool=([prev] if prev>=0 else [])+[j for j in (0,1) if j!=prev];k=-1
  for j in pool:
   if j in seen and cc[j,1]>0 and (k<0 or cc[j,1]*cc[k,0]>cc[k,1]*cc[j,0]):k=j
  prev=k
 return prev
def cert(a,s):
 return dict(bids=a['bid'][0].tolist(),raw=a['ev'][0].tolist(),info=a['info'][0].tolist(),old=int(a['old'][0]),pending=int(a['pre'][0,s]),v=a['v'][0].tolist(),mass=a['M'][0,s].tolist(),route=a['route'][0,s].tolist())
def worker(arg):
 i,out,wire=arg;c,S,lib,ip,e,l,md,L,old=world18(i,out,wire);N=base_net();M=actor(wire);parent=TestValue(selected416(False));ct=Counter();phy=Counter()
 for w in range(1 if wire else 8):
  panels=[]
  for wi in (2*w,2*w+1):
   Z,_,dp,aa,bb=S.panel('blind',wi,84);panels.append(Z);dump(dp/'setup.json',dict(ordinary=aa,aux=bb))
  for k in 'UT':
   dest=out/'capture'/str(i)/f'window_{w}_{k}';dest.mkdir();boards=[];cards={};records={};jobs={};cache={};tickets=[];endstates={};reg=Registry(parent,418261+1727099*i+98123*w+1201*(k=='T'))
   with gzip.open(dest/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    def mark(tag,*args):obs_marker(f,tag,*args)
    def state(u,H):
     key=(u,tuple(H))
     if key not in cache:cache[key]=M.view(cards[u]['bundle'],cards[u]['inc'],H)
     return cache[key]
    def issue(group,u,H,s,b,slot):
     r=records[u];cd=cards[u];s=int(s);dep=len(H);t=3+dep;p=cd['tar'][s];key=f'{t}:{p}';v=state(u,H);paper=cert(v,s);no=len(tickets);mark('issue18',no,group,u,b,slot,dep,s,p,paper)
     if key not in r['tours']:
      job=jobs[u];job.E.stage='paid18';r['tours'][key]=actual(job,t,[p])
     z=r['tours'][key];y=rec(z,p);evv=entry(z,p,'event');sign=int(sym(np.r_[y,evv[:8]]));HH=H+[(s,sign)];a=state(u,HH);readout=int(a['old'][0]);assert readout==paper['route'][sign];emp=empirical(cd['stats'],cd['inc'],HH);T=dict(no=no,group=group,u=u,b=b,slot=slot,dep=dep,s=s,p=p,receipt=sign,terminal=int(y[1]),pre=paper,decision=readout,emp=emp,v=a['v'][0].tolist());tickets.append(T);mark('observed18',no,sign,readout,emp);return HH,T,y
    arms=('old','new','fill','fresh');hist={a:{} for a in arms};last={a:{} for a in arms};spent={a:0 for a in arms};limits=[]
    for b in range(8):
     half=b//4;wi=2*w+half;z=panels[half][k];n=5 if wire else 8
     if b%4==0:
      E=make_board(S,c,k,z,lib,ip,e,l,'blind',wi,Lane(f,wi));boards.append(E);rg=rng18(i,k,wi,wire,True);hs=rg.permutation(np.flatnonzero(z['reach']))[:4*n]
     for hh in hs[(b%4)*n:(b%4+1)*n]:
      h=int(hh);u=f'{wi}:{h}';r,j=prim(E,L[k],z,h,old[k],rg,md[k],N);records[u]=r;ct.update(ordinary=1,failed=r['failed']);mark('arrive18',b,u)
      if j is None:continue
      jobs[u]=j;cx,x=encode(j.tr,r['g'],j.opts,j.ps);rt,px,stats=pack(r,cx,x,j.ps);inc=int(r['base']>=0);tar=targets(r);cards[u]=dict(b=b,inc=inc,tar=tar,stats=stats,bundle=M.prepare(rt,px,stats,inc));ct.update(eligible=1,supported=inc,opened=1-inc);r['tours']={};mark('register18',b,u,inc,tar);endstates[u]={};basepick=0 if inc else -1
      if not inc:
       reg.register(oldcard(u,b,r,cx,x,j.ps))
       for aa in arms:hist[aa][u]=[]
       for aa in ('old','old_net','new','new_mask','new_mean','fill','fresh','base'):endstates[u][aa]=basepick
      else:endstates[u]['base']=basepick
     cap=reg.allowance(b);mark('cap18',b,cap);before_new=spent['new']
     for aa in arms:
      target=cap if aa!='fresh' else spent[aa]+(spent['new']-before_new)
      while spent[aa]<target:
       slot=spent[aa]
       if aa=='old':
        g=reg.grant('learn',b,slot);u=g['uid'];side=g['side'];hh=hist[aa][u];assert len(hh)==g['depth']
       else:
        pool=[u for u,h in hist[aa].items() if cards[u]['b']<b and len(h)<(1 if aa=='fresh' else 2) and last[aa].get(u,-1)!=b]
        scores=[state(u,hist[aa][u])['bid'][0] for u in pool];aix,sj=np.unravel_index(np.argmax(scores),(len(pool),2));side=int(sj);u=pool[aix];hh=hist[aa][u]
        if aa=='new' and scores[aix][side]<=0:break
       H,tkt,y=issue(aa,u,hh,side,b,slot);hist[aa][u]=H;last[aa][u]=b;spent[aa]+=1;ks=endstates[u]
       if aa=='old':
        keep=reg.pay('learn',b,slot,u,side,y);assert keep==tkt['emp'];ks.update(old=keep,old_net=tkt['decision'])
       elif aa=='new':ks.update(new=tkt['decision'],new_mask=tkt['pre']['pending'],new_mean=tkt['emp'])
       else:ks[aa]=tkt['decision']
     limits.append([b,cap,*[spent[a] for a in arms]]);mark('running18',limits[-1])
    first={};optional_order={}
    for u,cd in cards.items():
     s=int(np.argmax(state(u,[])['bid'][0]));H,tkt,_=issue('common',u,[],s,8,len(first));first[u]=H;ks=endstates[u]
     ks.update(stop=tkt['decision'],stop_mean=tkt['emp'],optional=tkt['decision'],optional_mask=tkt['decision'],optional_mean=tkt['emp'],random=tkt['decision'])
    for inc in (0,1):
     us=[u for u,d in cards.items() if d['inc']==inc];vv={u:state(u,first[u])['bid'][0] for u in us};order=sorted((u for u in us if max(vv[u])>0),key=lambda u:-max(vv[u]))[:len(us)//4];rr=np.random.default_rng(4180371+29189*i+71*w+1151*(k=='T')+inc);ru=[us[ix] for ix in rr.permutation(len(us))[:len(order)]];optional_order[str(inc)]=dict(eligible=len(us),quota=len(us)//4,selected=list(order),random=ru);mark('optional18',inc,optional_order[str(inc)])
     for group,seq in [('optional',order),('random',ru)]:
      for slot,u in enumerate(seq):
       s=int(np.argmax(vv[u]));H,tkt,_=issue(group,u,first[u],s,9,slot);ks=endstates[u];ks[group]=tkt['decision']
       if group=='optional':ks.update(optional_mask=tkt['pre']['pending'],optional_mean=tkt['emp'])
    mark('seal18',endstates);dump(dest/'locked.json',endstates)
    for u,j in jobs.items():
     r=records[u];j.E.stage='held18';r['held']=[compact(actual(j,t,targets(r))) for t in range(10,26)]
    mark('end18',len(jobs));dump(dest/'records.json',dict(rows=records,tickets=tickets,limits=limits,order=optional_order));ct.update(v416_tickets=spent['old'],active_tickets=spent['new'],fill_tickets=spent['fill'],distinct_tickets=spent['fresh']);[phy.update(j.ct) for j in boards]
 return dict(i=i,counts=ct,physical=phy)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=F/('wire_exam' if wire else 'exam1');ids=[0] if wire else list(range(8))
 if not wire:assert read(F/'wire_exam'/'audit.json')['complete']
 fit=F/('wire_fit' if wire else 'fit1');begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,fit=sha(fit/'exit.json'),versions={n:sha(F/n) for n in ('DESIGN.md','LEARNING.md','exam418.py','actor418.py','source418.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rs));print('complete',[(r['i'],r['counts']) for r in rs])

