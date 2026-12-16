from shared416 import *
from actor416 import TestValue
from card416 import initial,rec
from scheduler416 import Registry,AR,encode_json,serial
class Lane:
 def __init__(self,f,w):self.f=f;self.w=w
 def write(self,line):self.f.write('["n",'+str(self.w)+','+line.rstrip('\n')+']\n')
 def flush(self):self.f.flush()
def public(u,b,r,cx,x,ps):
 B,st=initial(cx,x,r);pair=[r['f']['pre'],r['f']['other']];return serial(dict(uid=u,birth=b,features=B,stats=st,pair=pair,bside=pair.index(r['b']),rules=[[r['opts'][ix] for ix in ps[j]] for j in pair],paid=[dict(whole=j,y=rec(r[stage],j)) for stage,j in zip(('one','two','three'),(r['q'],r['a'],r['b']))],forecast={n:r['f'][n] for n in ('mass','gap','pre','other','information')}))
def selected(wire):
 p=P/('wire_fit' if wire else 'fit1');q=read(p/'exit.json');f=p/f"epoch_{q['selected']}.npz";assert q['complete'] and sha(f)==q['sha'];return f
def worker(args):
 i,out,wire=args;c,S,lib,ip,e,l,md,L,old=setup416(i,out,wire);N=base_net();model=TestValue(selected(wire));pc=Counter();nums=Counter();start=time.monotonic()
 for w in range(1 if wire else 8):
  pairdat=[]
  for half in range(2):
   wave=w*2+half;Z,_,dp,aa,bb=S.panel('blind',wave,84);dump(dp/'setup.json',dict(ordinary=aa,aux=bb));pairdat.append((Z,dp))
  for k in 'UT':
   folder=out/'capture'/str(i)/f'window_{w}_{k}';folder.mkdir();jobs={};rows={};tours={};holds={};paid=0
   with gzip.open(folder/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw:
    def mark(tag,*a):raw.write(encode_json(['m',tag,*a])+'\n')
    reg=Registry(model,416993+9158101*i+239047*w+2917*(k=='T'));boards=[]
    for b in range(8):
     s=b//4;wave=w*2+s;z=pairdat[s][0][k];nb=2 if wire else 8
     if b%4==0:
      E=make_board(S,c,k,z,lib,ip,e,l,'blind',wave,Lane(raw,wave));boards.append(E);rg=rng(i,k,wave,wire,True);starts=rg.permutation(np.flatnonzero(z['reach']))[:4*nb]
     for jj,hh in enumerate(starts[(b%4)*nb:(b%4+1)*nb]):
      u=f'{wave}:{int(hh)}';r,j=prim(E,L[k],z,int(hh),old[k],rg,md[k],N);rows[u]=r;nums.update(ordinary=1,failed=r['failed']);mark('arrive',b,u)
      if j is not None:
       jobs[u]=j;nums['eligible']+=1
       if r['base']==-1:
        cx,x=encode(j.tr,r['g'],j.opts,j.ps);reg.register(public(u,b,r,cx,x,j.ps));tours[u]={};nums['opened']+=1;mark('register',b,u)
     limit=reg.allowance(b);mark('budget',b,paid,limit)
     for slot in range(paid,limit):
      for arm in AR:
       pick=reg.grant(arm,b,slot);u=pick['uid'];side=pick['side'];dep=pick['depth'];j=jobs[u];prior=reg.choice(arm,u)
       shadow=reg.grant(arm,b,slot,True) if arm=='learn' else None
       mark('grant',b,slot,arm,pick,prior,None if shadow is None else [shadow['uid'],shadow['side']])
       key=f'{dep}:{side}';shared=key in tours[u];ix=reg.cards[u]['pair'][side]
       if not shared:j.E.stage='revisit';tours[u][key]=trip(j,3+dep,[ix])
       rr=rec(tours[u][key],ix);after=reg.pay(arm,b,slot,u,side,rr);mark('receipt',b,slot,arm,u,key,shared,rr,after)
     paid=limit
     if b==3:
      snap=folder/'midpanel.json';snap.write_text(reg.save(),encoding='utf8');mark('save',b,sha(snap));reg=Registry.restore(model,snap.read_text(encoding='utf8'))
    locked={u:{arm:(reg.cards[u]['pair'][reg.choice(arm,u)] if reg.choice(arm,u)>=0 else -1) for arm in AR} for u in reg.cards}
    mark('seal',locked);dump(folder/'locks.json',locked)
    for u,j in jobs.items():
     r=rows[u];j.E.stage='held';menu=reg.cards[u]['pair'] if u in reg.cards else [r['base']];holds[u]=[trip(j,t,menu) for t in range(8,16)]
    mark('end',len(holds),paid);dump(folder/'records.json',dict(rows=rows,tours=tours,held=holds,paid=paid));nums['extra_per_arm']+=paid
    for E in boards:pc.update(E.ct)
 return dict(i=i,counts=nums,physical=pc,seconds=time.monotonic()-start)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=P/('wire_exam' if wire else 'exam1');ids=[0] if wire else list(range(8));f=selected(wire)
 if not wire:assert read(P/'wire_exam'/'audit.json')['complete']
 begin(out);start=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,weights=sha(f),base=sha(V/'fit1'/'short.npz'),sources={s:sha(P/s) for s in ('MODEL.md','PROTOCOL.md','LEARNING.md','shared416.py','exam416.py','actor416.py','scheduler416.py','card416.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,workers=rs));print([r['counts'] for r in rs],flush=True)

