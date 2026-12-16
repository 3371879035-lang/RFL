"""Independent stored audit: reconstruct public intervention effects, cost and timing. No actor/learner imports."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np,json,gzip,sys
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def util(r,y,g):return -1 if r&~y else int(bool((y&~r)&g))
def rel(x,y):return 0 if x is None or y is None else 2+int(x>y)-int(x<y)
def panel(d):
 i=int(d.parent.name);w,ph=d.name.split('_');w=int(w);dat=list(map(json.loads,gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8')));stats=Counter();cost=Counter();R=[];ordinary=[];adm=[];names=['active','repeat','uniform','other_uniform','miss_challenge','static','yoked_scalar','solo_scalar','no_final','candidate'];u=j(d/'usage.json')
 for k in 'UT':
  raw={};ref={};at={};plan={};ed=[];states=defaultdict(dict);reviews=[]
  for t,z in enumerate(dat):
   if z[0]!=k:continue
   tag=z[2]
   if tag=='ref':ref[z[3]]=z;at[z[3]]=t;cost.update(episodes=1,steps=len(z[6][8]),refs=1)
   elif tag=='episode':
    a=dict(h=z[4],t=z[5],plan=z[6],bit=z[8],tr=z[9],sub=z[10]);raw[z[3]]=a;plan[z[4],z[5],tuple(z[6])]=a;at[z[3]]=t;cost.update(episodes=1,steps=len(z[9]))
   elif tag=='edit':
    a=dict(h=z[4],t=z[5],plan=z[6],ix=z[7],old=z[8],new=z[9],fire=z[10],bit=z[11],tr=z[12],sub=z[13]);raw[z[3]]=a;ed.append(a);at[z[3]]=t;cost.update(episodes=1,steps=len(z[12]),conditional_edits=1)
   elif tag=='admission':reviews.append(z[3])
   elif tag in ('context','start','observed','parent_question','parent_receipt','first_issue','second_question','nominate','lock'):states[z[3]][tag]=t,z
  data=j(d/(k+'_cases.json'));sumterm=sumloc=0;nel=0
  for r in data['samples']:
   h=r['h'];st=states[h];ctx=st['context'][1];rt=r['root'];g=r['g'];m=r['menu'];sid=r['sid'];o=raw[sid];assert ctx[4:6]==[rt,g] and o['plan']==m[0] and st['start'][0]<at[sid]<st['observed'][0] and r['bit']==o['bit'] and o['t']==-1
   fail=not bool(g&o['bit']);assert fail==('j' in r)==('parent_question' in st);ordinary.append([i,k,w,ph,rt,r['deployed'],int(fail)]);stats.update(normal=1,failed=int(fail))
   if not fail:continue
   jj=r['j'];tt=r['t'];dim=r['dim'];sg=r['sg'];rf,left,right=r['first'];L=raw[left];J=raw[right];assert L['plan']==m[0] and J['plan']==m[jj] and ref[rf][4:6]==[h,0] and ref[rf][6][4]==rt and st['observed'][0]<st['parent_question'][0]<min(at[v] for v in (rf,left,right))<=max(at[v] for v in (rf,left,right))<st['parent_receipt'][0]
   def state(a):return a['tr'][tt][0][dim] if len(a['tr'])>tt else None
   def y(rr,ii):return util(ref[rr][6][7],raw[ii]['bit'],g)
   assert y(rf,right)-y(rf,left)==r['dy'] and rel(state(J),state(L))==r['seen'];ts=[t for t in range(4,min(tt,len(J['sub']),len(L['sub']))) if J['sub'][t]!=L['sub'][t]];assert ts==r['ts'] and bool(ts)==('q' in r)
   if not ts:continue
   N=len(ts);nel+=1;stats.update(eligible=1,multi=int(N>1));a0=r['actions'];assert a0==[[t,L['sub'][t],J['sub'][t]] for t in ts]
   def check(v,idx,tape,sl=(0,1,2,3)):
    rr=v['ref'];assert ref[rr][4:6]==[h,tape] and ref[rr][6][4]==rt;ids=v['ids'];times=[at[rr]]
    for p,ii,status,value in zip(sl,ids,v['S'],v['Y']):
     a=raw[ii];assert a['h']==h and a['t']==tape and a['plan']==m[jj if p in (1,3) else 0] and y(rr,ii)==value and state(a)==status and a['tr'][:4]==o['tr'][:4] and a['tr'][4][:2]==o['tr'][4][:2]
     if p>=2:
      tm,old,new=a0[idx];assert [a['ix'],a['old'],a['new']]==[tm,old if p==2 else new,new if p==2 else old]
     else:assert 'ix' not in a
     times.append(at[ii])
    assert len(sl)==len(ids)==len(v['S'])==len(v['Y']);return times
   def status(v):
    a,b,s,n=v['S'];return [rel(b,a),rel(s,a),rel(b,n)]
   def joint(v):return int(status(v)==[sg]*3)
   qs=r['q'];lo=r['loc'];nom=r['nom'];keep=r['keep'];first=r['first_test'];sec=r['second'];con=r['con'];a,b,c,lk=[st[n][0] for n in ('first_issue','second_question','nominate','lock')];t1=check(first,0,1);assert st['parent_receipt'][0]<a<min(t1)<=max(t1)<b<c<lk and st['second_question'][1][4:]==[first,qs,r['draw'],r['other'],r['read1'],r['qscore']] and st['nominate'][1][4:]==[lo,nom,r['mu']] and st['lock'][1][4:]==[con,keep,r['margin']]
   assert set(qs)==set(names) and qs['repeat']==0 and qs['uniform']==r['draw'] and qs['other_uniform']==r['other'] and qs['miss_challenge']==int(N>1 and not joint(first)) and qs['active']==qs['yoked_scalar']==qs['no_final']
   for mode in ('active','static','solo_scalar'):assert qs[mode]==int(np.argmax(r['qscore'][mode]))
   for s,v in sec.items():
    t2=check(v,int(s),2);assert b<min(t2)<=max(t2)<c
   H=[];gy={};jp={};costs={};phys={};physical_vs={};stage_out={};rawdiff={};decision={}
   for ix,tests in enumerate(r['held']):
    hv=[]
    for tape,v in enumerate(tests,4):
     assert min(check(v,ix,tape))>lk;hv.append([joint(v),*[x-v['Y'][0] for x in v['Y'][1:]]])
    H.append(np.asarray(hv))
   baseleg=sum(len(z['tr']) for z in (L,J))+len(ref[rf][6][8])
   for n in names:
    si=qs[n];ii=lo[n];p=nom[n];q=keep[n];obs=r['pred'][n];assert ii==max(dict.fromkeys([0,si]),key=lambda a:obs[a]) and p==1+int(np.argmax(r['selected'][n][1:])) and q==(p if r['margin'][n]>0 else 0)
    t3=check(con[n],ii,3,(0,p));assert c<min(t3)<=max(t3)<lk
    z=H[ii];gy[n]=float(z[:,q].mean()) if q else 0.;jp[n]=float(z[:,0].mean());assert gy[n]==r['gain'][n] and jp[n]==r['support'][n]
    def nstep(v):return len(ref[v['ref']][6][8])+sum(len(raw[x]['tr']) for x in v['ids'])
    costs[n]=baseleg+sum(nstep(v) for v in (first,sec[str(si)],con[n]));phys[n]=sum(raw[v['ids'][q]]['tr']!=raw[v['ids'][0]]['tr'] for v in r['held'][ii])
    mloc=lo['active'];mkeep=keep['active'];physical_vs[n]=sum(raw[v['ids'][q]]['tr']!=raw[ww['ids'][mkeep]]['tr'] for v,ww in zip(r['held'][ii],r['held'][mloc]))
    sk=sec[str(si)];master=sec[str(qs['active'])];rawdiff[n]=any(raw[sk['ids'][pp]]['tr']!=raw[master['ids'][pp]]['tr'] for pp in (2,3))
    latest=sk if ii==si else first;obsb=joint(latest);avg=(joint(first)+obsb)/2 if si==0 else obsb
    stage_out[n]=[float(np.mean((obs[ii]-z[:,0])**2)),float(np.mean((obsb-z[:,0])**2)),float(np.mean((avg-z[:,0])**2)),float(obs[ii])]
    decision[n]=[float(r['mu'][n]),float(r['margin'][n]),float(z[:,p].mean()),float(con[n]['Y'][1]-con[n]['Y'][0])]
   assert keep['no_final']==(nom['active'] if r['mu']['active']>0 else 0)
   if ph=='blind':assert r['tuition'] is None
   else:
    assert len(r['tuition'])==N
    for ix,ts0 in enumerate(r['tuition']):
     for tape,v in enumerate(ts0,1):
      times=check(v,ix,tape)
      if tape==1 and ix!=0 or tape==2 and ix not in set(qs.values()):
       # Parent episodes are shared, unissued conditional edits not read by the actor until after lock.
       assert min(times[-2:])>lk
   sumterm+=gy['candidate']-gy['active'];sumloc+=jp['candidate']-jp['active']
   R.append(dict(i=i,k=k,w=w,ph=ph,root=rt,g=g,t=tt,dim=dim,sg=sg,ts=ts,actions=a0,actual1=status(first),first_y=first['Y'],first_joint=joint(first),p0=r['pr'],p1=r['read1']['active'],prior2=r['anticipated'],q=qs,second_physical=rawdiff,actual2={s:status(v) for s,v in sec.items()},loc=lo,nom=nom,keep=keep,raw_gain=gy,support=jp,cost=costs,physical=phys,physical_vs=physical_vs,brier=stage_out,dec=decision,joint_by_tick=[v[:,0].tolist() for v in H],developed=r['deployed']))
  for x in ed:
   base=plan.get((x['h'],x['t'],tuple(x['plan'])))
   if base is None:stats['guard_no_extra_parent']+=1;continue
   t=x['ix'];fire=t<len(base['sub']) and base['sub'][t]==x['old'];assert x['fire']==fire
   if fire:assert x['tr'][:t]==base['tr'][:t] and x['tr'][t][:2]==base['tr'][t][:2] and x['sub'][t]==x['new']
   else:assert x['tr']==base['tr'] and x['sub']==base['sub']
   stats.update(guard_match=1,guard_fired=int(fire))
  if ph=='practice':adm.append((i,k,w,data['samples'][0]['deployed'],data['candidate'],sumterm,sumloc,nel,reviews,data['after']))
 assert cost==Counter(u['native']);return ph,stats,cost,u['up'],R,ordinary,adm
def main():
 inp=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();cfg=j(inp/'start.json')['cfg'];e=j(inp/'exit.json');assert e['complete'];ds=sorted(q.parent for q in inp.glob('[0-7]/*/usage.json'));assert len(ds)==len(cfg['sources'])*(e['waves']+cfg['blind_panels']);oset=defaultdict(set);c=defaultdict(Counter);a=defaultdict(Counter);up=defaultdict(Counter);acts=[];bl=defaultdict(set)
 with ProcessPoolExecutor(min(4,len(cfg['sources']))) as ex,gzip.open(out/'cases.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for ph,s,ct,uu,R,ordinary,ev in ex.map(panel,ds):
   c[ph].update(ct);a[ph].update(s);up[ph].update(uu);acts.extend(ev)
   for i,k,w,ph0,rt,tag,_ in ordinary:
    q=oset[i,k,ph0];assert rt not in q;q.add(rt)
    if ph0=='blind':bl[i,k].add(tag)
   for r in R:f.write(json.dumps(r,separators=(',',':'))+'\n')
 nd=Counter()
 for i in cfg['sources']:
  for k in 'UT':
   assert not oset[i,k,'practice'] & oset[i,k,'blind'];old='warm_source_omitted';st=sl=n=0
   for _,__,w,dep,can,u,l,num,rv,after in sorted(z for z in acts if z[:2]==(i,k)):
    assert dep==old;st+=u;sl+=l;n+=num
    if rv:
     v=rv[0];assert len(rv)==1 and v['old']==old and v['new']==can and [v['term'],v['local'],v['eligible']]==[st,sl,n] and v['admitted']==(st>0 or(st==0 and sl>0));old=can if v['admitted'] else old;nd['competitions']+=1;nd['adopted']+=int(v['admitted']);st=sl=n=0
    assert after==old
   assert bl[i,k]=={old}
 for ph in c:assert c[ph]==Counter(e['cost'][ph])
 res=dict(counts=a,cost=c,upstream=up,admissions=nd,elapsed=e['seconds'],wall=e['wall'],waves=e['waves']);(out/'audit.json').write_text(json.dumps(res,indent=2),encoding='utf8');print(a,nd)
if __name__=='__main__':main()
