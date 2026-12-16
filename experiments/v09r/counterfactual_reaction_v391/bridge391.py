from field391 import *
from program391 import PRE_NAMES
from scope_rule391 import rules,walk,effective
from pair_memory391 import observe_pair,node,offer,update
from stream391 import signed
from concurrent.futures import ProcessPoolExecutor
import time
def packing(H):return [[*k,*v] for k,v in sorted(H.items())]
def learn_crosses(d):
 H={k:{} for k in K};co=defaultdict(Counter);r=read(d/'generated_hypotheses.json')
 for p in sorted(d.glob('*_practice')):
  q=read(p/'tests_and_ordinary_before_terminal.json')['questions'];events=read(p/'test_feedback.json');assert len(events)==len(q)
  for z,ev in zip(q,events):
   k=z['k'];v=z['node'];g=z['g'];b=ev['base'];assert z['root']==ev['root'] and z['answers']==[r[k][str(v)]['a'],r[k][str(v)]['b']]
   for s,(ya,yb) in enumerate(ev['ends']):
    d0=signed(b,ya,g)-signed(b,yb,g);assert ((1 if s==0 else -1)*d0)==ev['d'][s];observe_pair(H[k],v,s,d0)
    co[k].update(represented=1,crossings=(s==0),formerly_unusable=int(z['incoming'][s] not in z['answers']))
 return H,co
def srcjob(args):
 i,c,r,src,inter=args;B.setup_cpu();torch.set_num_threads(1);study=Study391(i,c,r);s=study.s;d=study.d;fr=read(src/str(i)/'frozen.json');ad=read(src/str(i)/'adopt.json');md={k:Program.load(fr[k]['current_live']) for k in K};ret={k:Program.load(fr[k]['retained_live']) for k in K};R={k:rules(m) for k,m in md.items()};H,inits=learn_crosses(inter/str(i));save(d/'actual_pair_memory.json',dict(memory={k:packing(v) for k,v in H.items()},input=inits));edges={k:{} for k in K};choice={};project={};cost=Counter();out=defaultdict(Counter);cp=defaultdict(Counter);cx=defaultdict(Counter);examples={}
 for ph,ct in [('practice',2),('trial',1),('blind',2)]:
  train=ph=='practice'
  for j in range(ct):
   sites,P,up=s.public_sites(ph,j);dd=d/f'{j:03}_{ph}';cost.update({ph+'/up_'+k:v for k,v in up.items()});pre={};issued={};tables={};wanted=set();traces={};save(dd/'edge_memory_before.json',{k:packing(z) for k,z in edges.items()})
   for k in K:
    v=sites[k];ab,ca,pr=study.candidates(k,v);first=md[k].start(pr[:,0])[0];mainf=np.zeros(len(ab),int) if ad[k]=='reference' else (ret[k] if ad[k]=='ret_live' else md[k]).start(pr[:,0])[0];tables[k]=v,ab,pr,first,mainf
    pre.update({k+'_root':v['ids'],k+'_g':v['g'],k+'_ky':v['ky'],k+'_ab':ab,k+'_pre':pr,k+'_first':first,k+'_main_first':mainf})
   dump(dd/'before_first.npz',pre)
   with gzip.open(dd/'public_prefixes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as of:
    def prefix(v,h,a):
     key=tuple(map(int,v['ky'][h]))+(int(a),)
     if key not in traces:
      rec=s.open_prefix(key[0],key[1:]);assert rec[0][:4]==v['O'][h] and rec[1][:3]==v['Q'][h] and rec[2][:3]==v['A'][h];traces[key]=rec;of.write(json.dumps([key,*rec],separators=(',',':'))+'\n');cost[ph+'/preview_steps']+=len(rec[1])
     return key,traces[key]
    def getmove(v,h,ab,u,pr,model,scoped):
     key,(o,q,e)=prefix(v,h,ab[h,u]);nm=-1;orig=-1;path={}
     if len(o)==5:
      nm=o[4][9];obs=livefeatures(o[3],o[4],q[-1],e[-1]);x=pr[h,u];orig=int(model.respond(x[None],obs[None],np.ones(1,bool),np.array([nm]))[0][0]);path=walk(model,np.r_[x,obs]) if scoped else {}
     return key,nm,orig,path
    def requested(key,r0,nm):return key+(-1 if nm<0 or effective(r0,nm)==nm else r0,)
    for k in K:
     v,ab,pr,first,mainf=tables[k];issued[k]=[]
     for h in range(len(ab)):
      u=int(first[h]);key,nm,orig,path=getmove(v,h,ab,u,pr,md[k],True);v0,side=node(path,H[k],R[k],nm);alts,third=offer(H[k],R[k],v0,side,orig,nm,edges[k]);off={r4 for r4 in (alts['side'],alts['pool']) if effective(r4,nm)!=effective(orig,nm)} if third else set();b=int(ab[h,0]);sr=tuple(map(int,v['ky'][h]))+(b,-1)
      ords={role:requested(key,r4,nm) for role,r4 in dict(raw=orig,**alts).items()};ords['base']=sr;gg=int(v['g'][h]);cc=cx[ph+'/'+k];cc.update(n=1,scope=int(v0>=0),third=int(third),third_offer=int(bool(off)),different_side_pool=int(effective(alts['side'],nm)!=effective(alts['pool'],nm)))
      if train and not off:continue
      if not train:
       if ad[k]=='reference':ma=sr
       else:
        main_model=ret[k] if ad[k]=='ret_live' else md[k];mk,mn,mr,_=getmove(v,h,ab,int(mainf[h]),pr,main_model,False);ma=requested(mk,mr,mn)
       ords['main']=ma
       if ph=='blind':ords['selected']=ords[choice[k]];ords['project']=ords[project[k]]
      else:ords={n:ords[n] for n in ('raw','base','side','pool')}
      for kk in ords.values():
       # For the separately measured incumbent the prefix is also a genuine public run.
       if kk[:-1] not in traces:prefix(v,h,kk[-2])
       wanted.add(kk)
      issued[k].append(dict(h=h,root=int(v['ids'][h]),g=gg,v=v0,s=side,incoming=orig,nom=nm,third=third,switches=sorted(off),sub=alts,orders=ords))
   save(dd/'plans_before_terminals.json',issued);measured={}
   with gzip.open(dd/'terminal_routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    for key in sorted(wanted):
     bit,tr,rc=s.factorial_route(key[0],key[1:]);o,q,e=traces[key[:-1]];assert q==[v[1] for v in rc[:4]] and e==[v[2] for v in rc[:4]] and [v[0]+[v[1]] for v in tr[:4]]==o[:4];assert len(o)!=5 or (o[4]==tr[4][0]+[tr[4][1]] and rc[4][1]==effective(key[-1],o[4][9]));measured[key]=bit;f.write(json.dumps([key,bit,tr,rc],separators=(',',':'))+'\n');cost[ph+'/terminal_steps']+=len(tr)
   cost[ph+'/routes']+=len(measured);facts={}
   for k,rows in issued.items():
    arr=[];ys=Counter()
    for row in rows:
     orders=row['orders'];bits={n:measured[key] for n,key in orders.items()};Y={m:signed(bits['base'],bz,row['g']) for m,bz in bits.items()};assert Y['base']==0;delta={};vv,ss,inc=row['v'],row['s'],row['incoming']
     if train:
      for r4 in row['switches']:
       whose='side' if r4==row['sub']['side'] else 'pool';d0=Y[whose]-Y['raw'];delta[r4]=d0;update(edges[k],vv,ss,inc,r4,d0);cx[ph+'/'+k].update(edges_measured=1,positive=d0>0,negative=d0<0,tied=d0==0)
     else:
      for m,val in Y.items():
       ys[m]+=val;diff=val-Y['raw'];out[ph+'/'+k+'/'+m].update(n=1,safe=val>0,lost=val<0,net=val,changed=orders[m]!=orders['raw'],better=diff>0,worse=diff<0,delta=diff)
      for aa,bb in [('bridged','bridged_pool'),('side','pool'),('bridged','side'),('within','raw')]:
       dx=Y[aa]-Y[bb];cp[ph+'/'+k+'/'+aa+'>'+bb].update(n=1,changed=orders[aa]!=orders[bb],better=dx>0,worse=dx<0,delta=dx)
      if ph=='blind' and row['third'] and (Y['bridged']!=Y['raw'] or Y['side']!=Y['raw']):examples.setdefault(k+('/bridged_better' if Y['bridged']>Y['raw'] else '/bridged_worse' if Y['bridged']<Y['raw'] else '/unverified'),dict(source=i,panel=j,row=row,bits=bits,Y=Y))
     arr.append(dict(root=row['root'],bits=bits,edge_delta=delta))
    facts[k]=arr
    if ph=='trial':choice[k]='bridged' if ys['bridged']>ys['raw'] else 'raw';project[k]='bridged' if ys['bridged']>max(ys['raw'],ys['main'],0) else 'main'
   save(dd/'observed.json',facts);s.free(P)
  if train:save(d/'tested_edges.json',{k:packing(v) for k,v in edges.items()})
  if ph=='trial':save(d/'whole_choice_before_blind.json',dict(local=choice,project=project))
 z=dict(cost=cost,scores=out,contrasts=cp,coverage=cx,evidence=inits,local=choice,project=project,examples=examples);save(d/'summary.json',z);return z
def main():
 src=E/'run1';inter=E/'intervene1';assert read(inter/'exit.json')['complete'] and (inter/'readout/summary.json').exists();c=read(src/'start.json')['cfg'];c.update(starts=dict(practice=1691000000,trial=1697000000,blind=1703000000),phases=dict(practice=600,trial=600,blind=600));r=E/'bridge1';r.mkdir();s=time.monotonic();ok=False;save(r/'start.json',dict(cfg=c,pins=B.pin([E/'PAIR_MEMORY.md',E/'pair_memory391.py',Path(__file__),inter/'readout/summary.json',src/'train_end.json'])));D={k:defaultdict(Counter) for k in ('scores','contrasts','coverage','evidence')};co=Counter();ad=Counter();xx={}
 try:
  with ProcessPoolExecutor(max_workers=min(6,len(c['sources']))) as pool:
   for z in pool.map(srcjob,[(i,c,r,src,inter) for i in c['sources']]):
    co.update(z['cost'])
    for nm,d in D.items():
     for k,x in z[nm].items():d[k].update(x)
    for nm in ('local','project'):ad.update(nm+'/'+k+'/'+v for k,v in z[nm].items())
    for k,v in z['examples'].items():xx.setdefault(k,v)
  save(r/'summary.json',dict(**D,cost=co,choices=ad,examples=xx));ok=True
 finally:save(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-s))
if __name__=='__main__':main()
