"""Re-read logged actions/observations and freeze the field analysis data. No native simulator is run."""
from env435 import HOME,rd,wr,digest,encode,packx,EDGES,Counter
from decide435 import BRANCH,Model,nominations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,gzip,json,numpy as np,time,sys
def outcome(b,r,g):
 return [int((r&~b)==0 and (b&~r&g)!=0),int((r&~b)!=0)]
def receipt(raw,rules,g):
 ctr={int(k):v for k,v in raw['ctrl'].items()};rf=raw['ref'];val={k:np.array(outcome(c['bit'],rf['bit'],g),int) for k,c in ctr.items()};rs={};cs={}
 for s,c in ctr.items():
  assert len(c['tr'])==len(c['sub']) and len(c['opp'])==2 and c['bit'] in range(4)
  for j,(t,fr,to) in enumerate(rules):
   if not s&(1<<j):assert c['opp'][j]==int(t<len(c['sub']) and c['sub'][t]==fr)
   if s&(1<<j) and c['opp'][j]:assert c['sub'][t]==to
 for d,(lo,hi) in enumerate(EDGES):
  if lo not in ctr or hi not in ctr:continue
  a,b=ctr[lo],ctr[hi];j=d//2;t,fr,to=rules[j];different=[k for k,(x,y) in enumerate(zip(a['sub'],b['sub'])) if x!=y]
  fire=bool(different)
  assert fire==bool(a['opp'][j])==bool(b['opp'][j])
  if not fire:assert a['tr']==b['tr'] and a['sub']==b['sub'] and a['bit']==b['bit'];m=0
  else:
   assert different[0]==t and a['sub'][t]==fr and b['sub'][t]==to and a['tr'][:t]==b['tr'][:t]
   common=list(zip(a['tr'][t+1:t+3],b['tr'][t+1:t+3]));m=3 if not common else (2 if any(x[0][1:9]!=y[0][1:9] for x,y in common) else 1)
  od=b['opp'][1-j]-a['opp'][1-j];assert (j!=1 or od==0);diff=val[hi]-val[lo];rs[d]=int((3*(diff[0]+1)+diff[1]+1)*12+3*m+od+1)
 for v in (1,2,3):
  if 0 in val and v in val:
   a,b=val[v]-val[0];cs[v]=int(3*(a+1)+b+1)
 costs={k:len(v['tr']) for k,v in ctr.items()};return rs,cs,lambda pair:rf['steps']+sum(costs[s] for s in pair)
def clean(z):return {int(k):v for k,v in z.items()}
def audit_train(i):
 out=HOME/'experience';p=out/f'part_{i}.npz';ex=rd(out/f'exit_{i}.json');assert digest(p)==ex['sha']
 with np.load(p) as a,gzip.open(out/f'source_{i}.jsonl.gz','rb') as f:
  for k,row in enumerate(map(json.loads,f)):
   mt=row['meta'];rules=mt['rules'];g=mt['goal'];assert mt['root']==a['ids'][k] and not mt['original']['bit']&g
   np.testing.assert_array_equal(packx(mt['original'],rules,g,mt['ties']),a['x'][k])
   for l,r in enumerate(row['ties']):
    assert r['t']==l and receipt(r,rules,g)[1][3]==4
   r=row['first'];z,c,_=receipt(r,rules,g);assert r['t']==16 and [z[d] for d in range(4)]==a['z'][k,0].tolist() and [c[v] for v in (1,2,3)]==a['c'][k,0].tolist()
  assert k+1==ex['n']==len(a['ids'])
 return ex['n']
def same(a,b):
 if isinstance(a,dict):assert set(a)==set(b);[same(a[k],b[k]) for k in a]
 elif isinstance(a,(float,list)):np.testing.assert_allclose(a,b,atol=2e-12,rtol=2e-12)
 else:assert a==b
def audit(i):
 o=HOME/'field';ex=rd(o/f'exit_{i}.json');p=o/f'chronology_{i}.jsonl.gz';assert digest(p)==ex['sha']
 fit=rd(HOME/'fit'/'done.json');ck=[HOME/'fit'/v['file'] for v in fit['selected']];ws=[digest(f) for f in ck];model=Model(ck);rows=[];held_ct=Counter()
 with gzip.open(p,'rb') as fp:
  stream=iter(map(json.loads,fp))
  def tag(name):
   s,v=next(stream);assert s==name,(s,name);return v
  assert tag('fixed_heads')==ws
  for s,t in stream:
   assert s=='failure_and_two_ties';mt=t['meta'];g=mt['goal'];r=mt['rules'];assert r[0][0]<r[1][0] and not mt['original']['bit']&g
   for j,q in enumerate(t['ties']):
    assert q['t']==j and receipt(q,r,g)[1][3]==4;assert mt['ties'][j]==[q['ctrl']['0']['bit'],q['ctrl']['3']['bit'],q['ref']['bit']]
   x=packx(mt['original'],r,g,mt['ties']);np.testing.assert_array_equal(x,mt['x']);key='%s:%s:%s:%s:public435'%(i,mt['k'],mt['w'],mt['h']);un=int.from_bytes(hashlib.blake2s(key.encode(),digest_size=4).digest(),'little')%4
   w,plan=model.propose(x,un);ticket=tag('before_diagnostic');assert ticket['chosen']==plan['chosen'] and ticket['uniform']==un and ticket['ordinary_first']==plan['ordinary_first'];same(ticket['prior'],plan['prior'])
   for a,b in zip(ticket['hypotheses'],plan['hypotheses']):
    same(a,b);np.testing.assert_allclose(np.array(a['h'])@np.array(a['process']),np.array(a['pz']).reshape(9,12).sum(0),atol=2e-7)
   diag=tag('diagnostic_execution');assert diag['raw']['t']==8;z,c,pr8=receipt(diag['raw'],r,g);s0,s1=ticket['chosen'],un;ordinary=ticket['ordinary_first'];z0=clean(diag['z']);c0=clean(diag['c']);assert set(z0)=={s0,s1} and set(c0)=={ordinary,3} and all(z[d]==v for d,v in z0.items()) and all(c[d]==v for d,v in c0.items())
   ns=nominations(model,w,plan,z0,c0);pros=tag('proposed_whole_before_fresh_practice');assert set(pros)==set(BRANCH)
   for a,(wa,b) in ns.items():
    assert pros[a]['nom']==b
    if wa is not None:same(pros[a]['after'],model.judge(wa))
   chk=tag('whole_practice');assert chk['raw']['t']==9;_,cv,pr9=receipt(chk['raw'],r,g);cs=clean(chk['c']);assert set(cs)=={b for wa,b in ns.values()} and all(cv[b]==c for b,c in cs.items())
   locks=tag('final_decisions_before_holdout');practice={}
   for a,(wa,b) in ns.items():
    v=locks[a]
    if wa is not None:
     pre=model.finish(wa,b,cs[b]);same(v['final'],pre['final']);assert v['act']==pre['act']
    else:assert v['act']==(3 if (c0[3]//3-c0[3]%3)+(cs[3]//3-cs[3]%3)>0 else 0)
    pa=EDGES[s0] if a in ('active','terminal','masked') else EDGES[s1] if a=='uniform' else (0,ordinary if a=='ordinary' else 3)
    assert v['steps']==[pr8(pa),pr9((0,b))] and v['act'] in (0,b)
    # Charge the actual consequences of the four non-reference practice trajectories to the arm that purchased them.
    bought=[(raw['ctrl'][str(s)]['bit'],raw['ref']['bit']) for raw,masks in ((diag['raw'],pa),(chk['raw'],(0,b))) for s in masks]
    practice[a]=np.sum([outcome(bit,ref,g) for bit,ref in bought],axis=0).tolist()
   zz=[];cc=[]
   for tm in range(24,56):
    s=tag('independent_check');assert s['raw']['t']==tm;zd,cd,pr=receipt(s['raw'],r,g);assert [zd[d] for d in range(4)]==s['z'] and [cd[d] for d in (1,2,3)]==s['c'];zz.append(s['z']);cc.append(s['c']);held_ct['episodes']+=5;held_ct['steps']+=pr(range(4))
   assert tag('end_case')==mt['root']
   # Only the acquisition/decision artifacts needed for statistics; all full physical trajectories remain upstream.
   rows.append(dict(root=mt['root'],g=g,i=i,k=mt['k'],w=mt['w'],h=mt['h'],rules=r,ties=mt['ties'],ticket=ticket,z=z0,c0=c0,pros=pros,verify=cs,locks=locks,practice=practice,Z=zz,C=cc))
 assert len(rows)==ex['stats']['eligible'];f=o/f'verified_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=1) as fp:fp.write(encode(rows))
 return dict(i=i,n=len(rows),sha=digest(f),held=held_ct,historical_first_and_ties=audit_train(i))
if __name__=='__main__':
 o=HOME/'field';assert rd(o/'done.json')['complete']
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(audit,range(8)))
 rt=set()
 for i in range(8):
  with gzip.open(o/f'verified_{i}.json.gz','rb') as f:rt.update(r['root'] for r in json.load(f))
 with np.load(HOME/'fit'/'ids.npz') as z:
  tr=set(z['train'].tolist());dv=set(z['dev'].tolist());assert not tr&dv and not rt&(tr|dv)
 wr(o/'audit.json',dict(complete=True,workers=rs,train_roots=len(tr),dev_roots=len(dv),field_roots=len(rt),overlap=0,code=digest(Path(__file__))))

