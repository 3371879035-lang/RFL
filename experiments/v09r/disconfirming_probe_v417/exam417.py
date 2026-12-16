from core417 import *
from actor417 import ProbeNet
from planner417 import OPEN,SUP,make_plans,nomination,settled,choose_case
def weights(wire):
 o=D/('wire_fit' if wire else 'fit1');q=read(o/'exit.json');p=o/f"epoch{q['epoch']}.npz";assert q['complete'] and sha(p)==q['sha'];return p
def case(u,b,r,cx,x,ps):
 gr,px,st=pack(r,cx,x,ps);m=menu(r);tar=targets(r)
 return serial(dict(uid=u,birth=b,inc=int(r['base']>=0),root=gr,px=px,stats=st,menu=m,targets=tar,rules={j:[r['opts'][s] for s in ps[j]] for j in m},old=None if r['base']>=0 else public416(u,b,r,cx,x,ps)))
def slot_seed(i,k,w,b,slot,sup=False):return 41783781+i*3198389+(k=='T')*37693+w*87211+b*9973+slot*1069+sup*712113
def worker(arg):
 i,out,wire=arg;c,S,lib,ip,e,l,md,L,old=world(i,out,wire);N=base_net();parent=TestValue(selected416(False));model=ProbeNet(weights(wire));nums=Counter();pc=Counter();st=time.monotonic()
 for w in range(1 if wire else 12):
  pair=[]
  for wi in (2*w,2*w+1):
   Z,_,dp,aa,bb=S.panel('blind',wi,84);dump(dp/'setup.json',dict(ordinary=aa,aux=bb));pair.append(Z)
  for k in 'UT':
   dest=out/'capture'/str(i)/f'window_{w}_{k}';dest.mkdir();rows={};jobs={};tours={};holds={};boards=[]
   with gzip.open(dest/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw:
    mark=lambda *a:obs_marker(raw,*a)
    reg=Registry(parent,4178759+915131*i+130049*w+1879*(k=='T'));state=dict(cards={},assigned=[],locks={},packet=None);paid=0
    def test(group,b,slot,u,arm,why,t,p):
     mark('issue',group,b,slot,u,arm,why,t,p);j=jobs[u];key=f'{t}:{p}';shared=key in tours[u]
     if not shared:j.E.stage='trial';tours[u][key]=actual(j,t,[p])
     z=tours[u][key];v=dict(y=rec(z,p),event=entry(z,p,'event'));mark('receive',group,b,slot,u,arm,why,t,p,shared,v);return v
    def openpacket(u,b,slot,group):
     card=state['cards'][u];seed=slot_seed(i,k,w,b,slot,group=='supported');ps=make_plans(card,model,parent,seed,b==7)
     mark('predictions',group,b,slot,u,seed,ps);hist={arm:test(group,b,slot,u,arm,'probe',3,p['probe']) for arm,p in ps.items()}
     return dict(uid=u,plans=ps,history=hist)
    def closepacket(pkt,b,slot,group):
     u=pkt['uid'];card=state['cards'][u];pdict=pkt['plans'];receipt=pkt['history']
     for arm,p in pdict.items():
      j,post=nomination(arm,p,receipt[arm],card,parent);mark('nominate',group,b,slot,u,arm,j,post);obs=test(group,b,slot,u,arm,'confirm',4,card['targets'][j]);kk=settled(card,p,receipt[arm],j,obs);lock=card['targets'][kk] if kk>=0 else -1;state['locks'][u][arm]=lock;mark('settled',group,b,slot,u,arm,lock)
    for b in range(8):
     half=b//4;wi=2*w+half;z=pair[half][k];size=4 if wire else 8
     if b%4==0:
      E=make_board(S,c,k,z,lib,ip,e,l,'blind',wi,Lane(raw,wi));boards.append(E);rg=rand(i,k,wi,wire,True);hhs=rg.permutation(np.flatnonzero(z['reach']))[:4*size]
     for nn,hh in enumerate(hhs[b%4*size:(b%4+1)*size]):
      r,j=prim(E,L[k],z,int(hh),old[k],rg,md[k],N);u=f'{wi}:{int(hh)}';rows[u]=r;nums.update(ordinary=1,failed=r['failed']);mark('arrive',b,u)
      if not j:continue
      jobs[u]=j;tours[u]={};cx,x=encode(j.tr,r['g'],j.opts,j.ps);cd=case(u,b,r,cx,x,j.ps);inc=cd['inc'];nums.update(eligible=1,supported=inc,opened=1-inc);state['cards'][u]=cd;state['locks'][u]={a:r['base'] for a in (SUP if inc else ('v416',*OPEN))};mark('register',b,u,inc)
      if inc:
       pp=openpacket(u,b,nn,'supported');closepacket(pp,b,nn,'supported')
      else:reg.register(cd['old'])
     end=reg.allowance(b);mark('budget',b,paid,end)
     for slot in range(paid,end):
      op=reg.grant('learn',b,slot);u=op['uid'];side=op['side'];dep=op['depth'];tar=state['cards'][u]['targets'];mark('oldgrant',b,slot,op);z1=test('open',b,slot,u,'v416','ordinary_revisit',3+dep,tar[side]);ki=reg.pay('learn',b,slot,u,side,z1['y']);lock=tar[ki] if ki>=0 else -1;state['locks'][u]['v416']=lock;mark('oldkeep',b,slot,u,lock)
      if slot%2==0:
       assert state['packet'] is None;u=choose_case(state['cards'],state['assigned'],reg,b);state['assigned'].append(u);state['packet']=openpacket(u,b,slot,'open')
      else:closepacket(state['packet'],b,slot,'open');state['packet']=None
     paid=end
     if b==3:
      path=dest/'midpanel.json';path.write_text(encode_json(dict(reg=json.loads(reg.save()),state=state)),encoding='utf8');mark('reload',b,sha(path));sn=read(path);reg=Registry.restore(parent,encode_json(sn['reg']));state=sn['state']
    mark('seal',state['locks']);dump(dest/'locks.json',state['locks'])
    for u,j in jobs.items():j.E.stage='held';holds[u]=[actual(j,t,targets(rows[u])) for t in range(8,16)]
    mark('end',len(jobs),paid);dump(dest/'records.json',dict(rows=rows,tours=tours,holds=holds,paid=paid));nums['open_tickets_per_arm']+=paid
    for E in boards:pc.update(E.ct)
 return dict(i=i,counts=nums,physical=pc,wall=time.monotonic()-st)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=D/('wire_exam' if wire else 'exam1');ids=list(range(2 if wire else 8))
 if not wire:assert read(D/'wire_exam'/'audit.json')['complete']
 begin(out);t=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,checkpoint=sha(weights(wire)),parent=sha(selected416(False)),hash={n:sha(D/n) for n in ('MODEL.md','PROTOCOL.md','FIT.md','core417.py','actor417.py','planner417.py','exam417.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-t,workers=rs));print([r['counts'] for r in rs])

