"""Independent file-only recount. No simulator/controller imports, never opens new tapes."""
import json,hashlib,sys,math
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
def read(n):return json.loads((D/n).read_bytes())
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
def verify(n):
 z=read(n)
 for k,h in z['files'].items():assert sha(k)==h,k
 return z['ns']
def signp(w,l):
 n=w+l
 return sum(math.comb(n,k) for k in range(w,n+1))/2**n
def result():
 start,seal,end=[verify(n) for n in ('design_lock.json','discovery_seal.json','environment_finish.json')];assert start<seal<end
 assert (D/'confirmation.json').stat().st_mtime_ns>=seal-1000000
 w=read('wire.json');assert [x['root'] for x in w]==list(range(2510*10**12,2510*10**12+4)) and all(len(set(x['prefix']))==1 for x in w)
 data=read('discovery.json');grade=read('confirmation.json');roots=read('roots.json')['environment'];assert [z['r'] for z in data]==[z['r'] for z in grade]==roots==list(range(2520*10**12,2520*10**12+256))
 wins=[0]*3;pick=[0]*3;reused=[0]*3;qs=[[0]*5 for _ in range(3)];tracks=[dict(discovery=[0,0],same_sign=[0,0],magnitude=[0,0],confirmed=[0,0],changed_layout=0,receipt_changed=0,discordant=[],both_have_candidates=0,any_opposite=0,eligible_pairs=0) for j in (1,2)];early=0
 for z,g in zip(data,grade):
  assert len(set(z['prefix']))==1;early+=z['prefix_steps']<32;foot=set(z['foot']);o=z['objects'];assert len(o)==3
  for j in (1,2):
   a=o[0];b=o[j];assert len(set(map(tuple,b)))==12
   for i,(p,q) in enumerate(zip(a,b)):
    if p!=q:assert (i>=10)==(j==1) and all(y*64+x not in foot for x,y in (p,q))
  assert sorted(z['order'])==list(range(5));s=[[0]*5 for _ in range(3)]
  for j,panel in enumerate(z['panel']):
   assert len(panel)==16;reused[j]+=z['reused'][j]
   for tape in panel:
    assert len(tape)==5
    for i,(v,n,h) in enumerate(tape):
     assert v in (0,1) and 0<n<=256 and (not v or n==256)
     wins[j]+=v;qs[j][i]+=v;pick[j]+=h;s[j][i]+=v
   for trace in z['receipts'][j]:
    for k,row in enumerate(trace):
     assert len(row)==10 and 0<=row[7]<=50 and len(row[9])==2
     assert all(max(abs(x-row[0]),abs(y-row[1]))<=10 for x,y in row[5])
     if row[6]:assert row[7]==49
  for j in (1,2):
   a=tracks[j-1];a['changed_layout']+=o[0]!=o[j];a['receipt_changed']+=z['receipts'][0][0]!=z['receipts'][j][0];a['both_have_candidates']+=all(max(s[k])>min(s[k]) for k in (0,j))
   pairs=[];order=z['order'];cross=0
   for idx,u in enumerate(order):
    for v in order[idx+1:]:
     d,h=s[0][u]-s[0][v],s[j][u]-s[j][v]
     if d*h<0:
      cross+=1
      if min(abs(d),abs(h))>=2:pairs.append([u,v,d,h])
   a['any_opposite']+=bool(cross);a['eligible_pairs']+=len(pairs);nom=max(pairs,key=lambda b:min(abs(b[2]),abs(b[3]))) if pairs else None
   assert z['noms'][j-1]==nom
   vals=g['result'][j-1]
   if nom is None:assert vals is None;continue
   side=int(nom[2]<0);a['discovery'][side]+=1;stats=[]
   for ix,rows in enumerate(vals):
    assert len(rows)==32;fl=1 if nom[2+ix]>0 else -1
    ds=[(t[0][0]-t[1][0])*fl for t in rows];hit,lose=ds.count(1),ds.count(-1);stats.append((hit-lose,signp(hit,lose)));a['discordant'].append([z['r'],ix,hit,lose])
   a['same_sign'][side]+=all(d>0 for d,p in stats);a['magnitude'][side]+=all(d>=4 for d,p in stats);a['confirmed'][side]+=all(d>=4 and p<=.05 for d,p in stats)
 den=len(roots)*16*5;ok=min(tracks[0]['confirmed'])>=32 and all(.25<=wins[j]/den<=.75 for j in (0,1))
 return dict(status='ENVIRONMENT_PASS' if ok else 'STOP_ENVIRONMENT_GATE',stage='A0',formal_opened=False,trained=False,roots=len(roots),early_prefixes=early,wiring=wins and w,order=['original','boost_only','treasure_only'],episodes_per_layout=den,escapes=wins,escapes_by_policy=qs,pickups=pick,reused=reused,boost=tracks[0],treasure=tracks[1],seal_ns=[start,seal,end],files={p.name:sha(p.name) for p in sorted(D.iterdir()) if p.is_file() and p.name not in ('RESULTS.json','README.md')})
if __name__=='__main__':
 x=result()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as f:json.dump(x,f,indent=2)
 if (D/'RESULTS.json').exists():assert read('RESULTS.json')==x
 print('VERIFIED',x['status'])

