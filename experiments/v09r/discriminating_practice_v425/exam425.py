from fit425 import *
from read419 import opening,verify_trip,fresh
import hashlib
def emboss(c):
 # Hash the complete conditional prediction tables before either allowed future test, not only the action used.
 h=hashlib.sha256()
 def send(x):h.update(np.ascontiguousarray(np.round(np.asarray(x,dtype='<f8'),10)).tobytes())
 send([c['q'],c['ask'],c['m']]);out=[]
 for a in c['arms']:
  send([a['arm'],a['r'],a['ok'],a['score']]);send(a['cv']);z=dict(r=a['r'],support=a['ok'],score=a['score'],cross=a['cv'])
  if a['ok']:
   t=a['tab'];send([t['pi'],t['v']]);send(t['u'])
   for name in ('P','full','terminal','maskfull','maskterm','pre6','pre6term'):send(t[name])
   z['high_probability']=t['pi'];z['two_predicted_effects']=t['u'].tolist()
  out.append(z)
 return dict(q=c['q'],ask=c['ask'],m=c['m'],digest=h.hexdigest(),candidates=out)
def setup(wire):
 eq=loadall();rd=Reader();mi=read(P25/'fit1'/'model.json') if not wire else dict(weights=[.34,.33,.33],kappa=kappa());return base_net(),oldactor(False),learned(False),loader(False),weights421(False),eq,rd,mi
def embed1(B,d):
 return embed(B,*[np.asarray(d[n])[None,...] for n in ('root','px','stats','s','o','inc')])[0]
def retained(rd,c,tok6,x6,tok7,x7,wt,kap,coin,sbefore,oldfull,oldeight):
 e6=[];e7=[]
 for i in (0,1):
  a,b=glimpse(rd,c,i,tok6[i],x6[i],tok7,x7);e6.append(a);e7.append(b)
 vals,act,qs=family(c,c['ask'],e6,e7,kap,wt,coin,sbefore,oldfull,oldeight);return dict(e6=e6,e7=e7,value=vals,keep=act,questions=qs)
def observe6(rd,c,tok6,x6,weights,kap):
 result=[]
 for i in (0,1):
  z=rd.code1(c['arms'][i],tok6[i],x6[i]);p=heads(c,i,z,0,kap,final=False);result.append([z,float(p@weights)])
 return result
def work(arg):
 i,o,wire=arg;st=world425(i,o,wire);N,M,C,R,W,eq,rd,mi=setup(wire);B=eq[0];ct=Counter();ph=Counter();tm=time.monotonic()
 for w in range(1 if wire else 32):
  pan=panels19(st,w,'blind')
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,boards,n,gr=common19(st,pan,k,i,w,wire,'blind',f,N,M);ct.update(n);pp={u:p for u,p in public_batch(cs,gr,M,C,R,W,B).items() if not cs[u]['inc']};obs_marker(f,'ask4', {u:p['J'] for u,p in pp.items()});v4={};tk4={}
    for u,p in pp.items():
     d=cs[u];job=d['job'];g=d['tar'][p['J']];job.E.stage='initial425';z=actual(job,4,[g]);rows[u]['t4']=z;tk4[u]=token(z,g);obs_marker(f,'seen4',u,tk4[u]);v4[u]=initial424(eq,p,tk4[u],process(z,g),0)
    obs_marker(f,'ask5',v4);reads={};cards={};stt={};ordered={};six={};locks={}
    for u,p in pp.items():
     d=cs[u];job=d['job'];v=v4[u];q=v['q'];s=p['s'];idx=s if not q else 1-s;ta=[d['tar'][idx],d['tar'][1-idx]];job.E.stage='target425';z=actual(job,5,[ta[0]]);rows[u]['t5']=z;k5=token(z,ta[0]);b=disposition(v,k5,process(z,ta[0]),B);reads[u]=b;obs_marker(f,'seen5',u,k5,b['b'])
     stv=choose_stratum(b,public_coin(i,w,k,u));ct.update(binary_disputes=int(b['primary']),binary_agreements=int(b['agree']))
     if not stv:continue
     ordered[u]=ta;stt[u]=stv;cards[u]=rd.prepare(embed1(B,d),p['j'],tk4[u],q,k5,b['m'])
    obs_marker(f,'ask6',{u:[stt[u],public_coin(i,w,k,u,55)%2,emboss(v)] for u,v in cards.items()})
    for u,c in cards.items():
     job=cs[u]['job'];ta=ordered[u];job.E.stage='question425';z=actual(job,6,ta);rows[u]['t6']=z;obs=[token(z,g) for g in ta];xx=[process(z,g) for g in ta];six[u]=obs,xx;obs_marker(f,'seen6',u,observe6(rd,c,obs,xx,mi['weights'],mi['kappa']))
    obs_marker(f,'ask7',{u:ta[0] for u,ta in ordered.items()})
    for u,c in cards.items():
     job=cs[u]['job'];g=ordered[u][0];job.E.stage='whole425';z=actual(job,7,[g]);rows[u]['t7']=z;v=v4[u];b=reads[u];locks[u]=retained(rd,c,*six[u],token(z,g),process(z,g),mi['weights'],mi['kappa'],public_coin(i,w,k,u,55)%2,v['sum_before']+DU[b['k']],b['af'],b['ae']);obs_marker(f,'seen7',u,locks[u]['e7'])
    obs_marker(f,'seal425',locks)
    for u in cards:
     job=cs[u]['job'];job.E.stage='future425';rows[u]['held425']=[compact(actual(job,t,cs[u]['tar'])) for t in range(24,56)]
    obs_marker(f,'end425',len(cards));dump(fo/'records.json',dict(rows=rows,funded=gr));ct.update(screen=len(pp),primary=sum(v==1 for v in stt.values()),secondary=sum(v==2 for v in stt.values()),held_pairs=32*len(cards));[ph.update(bd.ct) for bd in boards]
 return dict(i=i,counts=ct,physical=ph,wall=time.monotonic()-tm)
def run(wire):
 o=P25/('wire1' if wire else 'blind1');ids=[0] if wire else list(range(8));begin(o);tm=time.monotonic();versions={n:sha(P25/n) for n in ('PROTOCOL.md','MODEL.md','archive425.py','reason425.py','source425.py','fit425.py','exam425.py','audit425.py')};fit=None if wire else sha(P25/'fit1'/'model.json')
 if not wire:assert read(P25/'wire1'/'audit.json')['complete'] and read(P25/'fit1'/'model.json')['complete']
 dump(o/'start.json',dict(wire=wire,ids=ids,origin=782142500000+5000000000*int(wire),fit=fit,lib=sha(P25/'library'/'library.json'),versions=versions,windows=1 if wire else 32))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(work,[(i,o,wire) for i in ids]))
 dump(o/'exit.json',dict(complete=True,workers=rr,wall=time.monotonic()-tm));print([(r['i'],r['counts']) for r in rr],flush=True)
if __name__=='__main__':run(sys.argv[1]=='wire')
