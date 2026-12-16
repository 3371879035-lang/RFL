from pathlib import Path
import gzip,json,pickle,sys,hashlib
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from audit_reuse404_r2 import u,delta
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def panel(d):
 i=int(d.parent.name);zs=list(map(json.loads,gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8')));R=[];ct=Counter()
 for k in 'UT':
  rr={};rf={};at={};st=defaultdict(dict)
  for tm,z in enumerate(zs):
   if z[0]!=k:continue
   tag=z[2]
   if tag=='episode':rr[z[3]]=(z[4],z[5],z[6],None,z[8],z[9],z[10],None);at[z[3]]=tm;ct.update(episodes=1,steps=len(z[9]))
   elif tag=='edit':rr[z[3]]=(z[4],z[5],z[6],z[7:10],z[11],z[12],z[13],z[10]);at[z[3]]=tm;ct.update(episodes=1,steps=len(z[12]),conditional_edits=1)
   elif tag=='ref':rf[z[3]]=z;at[z[3]]=tm;ct.update(episodes=1,steps=len(z[6][8]),refs=1)
   elif tag in ('prospective','locked','context'):st[z[3]][tag]=tm,z
  for r in j(d/(k+'_cases.json')):
   h=r['h'];rt=r['root'];g=r['g'];m=r['m'];bb=r['b'];pa=r['pa'];ed=r['edit'];rule=r['rule'];ini,v0=st[h]['prospective'];lock,v1=st[h]['locked'];ps=r['picks'];assert v0[4:]==[rt,g,m,bb,r['aa'],pa,ed,rule] and v1[4:]==[r['pilot'],r['v'],ps,r['means']] and ini<lock
   def check(q,t):
    ref=q['ref'];assert q['t']==t and rf[ref][4:6]==[h,t] and rf[ref][6][4]==rt;ss=[rr[a] for a in q['ids']];b,p,e=ss;assert b[:3]==(h,t,m[bb]) and p[:3]==(h,t,m[pa]) and e[:3]==(h,t,m[pa]);ids=q['ids'];assert all(a[5][:4]==b[5][:4] and a[5][4][:2]==b[5][4][:2] for a in ss);ts=[at[z] for z in [ref,*ids]]
    if ed:
     tm=ed['t'];f=len(p[6])>tm and p[6][tm]==ed['a'];assert e[7]==f and e[3]==[tm,ed['a'],ed['b']]
     if f:assert e[6][:tm]==p[6][:tm] and e[6][tm]==ed['b']
     else:assert e[5]==p[5] and e[6]==p[6]
    else:assert len(set(ids))==1;f=False
    ys=[u(rf[ref][6][7],v[4],g) for v in ss];go=[int(bool(v[4]&g)) for v in ss];n=[len(v[5]) for v in ss];return ts,ss,ys,go,n,len(rf[ref][6][8])
   info=None;w=0;wr=0
   if ed:
    ts,ss,ys,_,steps,nref=check(r['pilot'],0);assert ini<min(ts)<=max(ts)<lock;w=sum(steps);wr=nref;tm,chan,sg=rule
    a,b=[v[5][tm][0][chan] if len(v[5])>tm else None for v in [ss[2],ss[1]]];l=0 if a is None or b is None else 2+int(a>b)-int(a<b);l=l if l in (0,2) else (3 if l==sg else 1);info=[ys[1]-ys[0],ys[2]-ys[0],l,int(ss[2][7]),int(ss[2][5]!=ss[1][5])];assert info==r['v'] and ps['base']==0 and ps['raw']==2 and ps['parent']==1 and ps['follow']==int(np.argmax([0,*info[:2]]))
    for n in ('past','terminal','current'):assert ps[n]==int(np.argmax([0,*r['means'][n]]))
   else:assert r['pilot'] is None and not any(ps.values())
   fy=[];fs=[];fn=[]
   for q,t in zip(r['eval'],(-1,1,2,3)):
    ts,ss,ys,gs,step,rc=check(q,t);assert min(ts)>lock;fy.append(ys);fs.append(gs);fn.append(step)
   R.append(dict(i=i,k=k,root=rt,h=h,g=g,donor=(ed['donor'] if ed else None),rule=rule,info=info,decision=ps,v=r['means'],value={n:[q[z] for q in fy] for n,z in ps.items()},success={n:[q[z] for q in fs] for n,z in ps.items()},steps={n:sum(q[z] for q in fn) for n,z in ps.items()},practice_steps=w,ref_steps=wr))
 assert ct==Counter(j(d/'usage.json')['native']);return R,ct
def summary(R):
 if not R:return {'n':0}
 o={};ps=R[0]['decision'];src=sum(r['donor'] is not None for r in R);actsteps=sum(r['practice_steps'] for r in R);refsteps=sum(r['ref_steps'] for r in R)
 for n in ps:
  def dv(alt,nat=False):return delta([float(r['value'][n][0]-r['value'][alt][0] if nat else np.mean(np.array(r['value'][n])-r['value'][alt])) for r in R])
  o[n]=dict(choices=dict(Counter(str(r['decision'][n]) for r in R)),utility=float(np.mean([r['value'][n] for r in R])),success=float(np.mean([r['success'][n] for r in R])),natural_success=float(np.mean([r['success'][n][0] for r in R])),vs_base=dv('base'),vs_parent=dv('parent'),vs_prior_only=dv('past'),vs_direct=dv('raw'),vs_terminal_only=dv('terminal'),natural_vs_base=dv('base',True),four_outcome_steps=sum(r['steps'][n] for r in R))
 return dict(n=len(R),eligible=src,practice_actor_episodes=3*src,practice_refs=src,practice_actor_steps=actsteps,practice_ref_steps=refsteps,changed_from_terminal=sum(r['decision']['current']!=r['decision']['terminal'] for r in R),changed_from_prior=sum(r['decision']['current']!=r['decision']['past'] for r in R),roles=o)
def main():
 run,ff,out=[P/v for v in sys.argv[1:4]];out.mkdir();start=j(run/'start.json');assert hashlib.sha256((ff/'decision.pkl').read_bytes()).hexdigest()==start['head'];ee=j(run/'exit.json');assert ee['complete'];S=start['sources'];C=Counter();R=[];seen=set()
 with (ff/'hypotheses.pkl').open('rb') as f:hi=pickle.load(f)
 with ProcessPoolExecutor(min(4,len(S))) as ex:
  for rs,ct in ex.map(panel,sorted(v.parent for v in run.glob('[0-7]/*/usage.json'))):
   C.update(ct)
   for r in rs:
    ky=r['i'],r['k'];assert r['root'] not in hi[ky] and (*ky,r['root']) not in seen;seen.add((*ky,r['root']))
    if r['donor'] is not None:assert tuple(r['rule'])==hi[ky][r['donor']]
   R.extend(rs)
 counts=Counter()
 for v in ee['usage']:counts.update(v['use'])
 assert counts==C;sub=[r for r in R if r['donor'] is not None];outcome=dict(native=C,all=summary(R),eligible=summary(sub),equal_pilot_terminal=summary([r for r in sub if r['info'][:2]==[0,0]]),source={str(i):summary([r for r in sub if r['i']==i]) for i in S});(out/'result.json').write_text(json.dumps(outcome,separators=(',',':')),encoding='utf8')
 with gzip.open(out/'recipients.jsonl.gz','xt',encoding='utf8') as f:
  for r in R:f.write(json.dumps(r,separators=(',',':'))+'\n')
 print(len(R),len(sub),C,outcome['eligible']['roles']['current'])
if __name__=='__main__':main()
