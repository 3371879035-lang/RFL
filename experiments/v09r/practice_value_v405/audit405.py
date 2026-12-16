"""Independent of learner & simulator: follow physical episode IDs, the public goals and three complete programs."""
from pathlib import Path
import sys,json,gzip,math,itertools,hashlib
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).resolve().parent;roles=('feedback','terminal','ordinary','simple')
def j(p):return json.loads(p.read_bytes())
def enc(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=lambda x:x.tolist())
def J(ref,bit,g):
 lost=int(bool(ref&~bit));won=int(not lost and bool((bit&~ref)&g));return [won,lost,int(bool(bit&g))]
def U(y):return y[0]-y[1]
def tri(seq):return [int(sum(q>0 for q in seq)),int(sum(q<0 for q in seq)),int(sum(q==0 for q in seq))]
def aud_panel(d):
 i=int(d.parent.name);wv=int(d.name.split('_')[0]);ph=d.name.split('_')[1];training=ph=='practice';cost=Counter();counts=Counter();allnew=[];rows=[];reviews=[];adm=[];groups={k:[] for k in 'UT'}
 with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as o:
  for z in map(json.loads,o):groups[z[0]].append(z)
 for k,lines in groups.items():
  Q={};Rf={};ctx={};start={};stage={};lock={};rout={};trial={};first_t1={};counts['panels_track']+=1
  for at,z in enumerate(lines):
   tag=z[2];key=z[3]
   if tag=='context':ctx[key]=z[4:];continue
   if tag=='episode':
    raw=(z[4],z[5],z[6],None,z[8],z[9],z[10],None);Q[key]=raw
   elif tag=='edit':
    raw=(z[4],z[5],z[6],z[7:10],z[11],z[12],z[13],z[10]);Q[key]=raw;cost.update(conditional_edits=1)
   elif tag=='ref':
    Rf[key]=(z[4],z[5],z[6][7],len(z[6][8]));assert z[6][4]==ctx[z[4]][0];cost.update(episodes=1,steps=len(z[6][8]),refs=1);continue
   elif tag=='intake':start[key]=(at,z);continue
   elif tag=='routing':rout[key,z[4]]=(at,z);continue
   elif tag=='retain':lock[key,z[4]]=(at,z);continue
   elif tag=='audit_branches_locked':stage[key]=(at,z);continue
   elif tag=='admission_intent':trial[key]=(at,z);continue
   else:continue
   h,t,_,_,_,tr,sub,_=raw;assert len(tr)==len(sub);cost.update(episodes=1,steps=len(tr))
   if t==1 and h not in first_t1:first_t1[h]=at
  c=j(d/(k+'_cases.json'));used=set();one=[]
  for h,g,sel,vals in c['reviews']:
   assert h not in used;used.add(h);assert trial[h][1][4]==sel
   for s,(a,b) in sel.items():
    q,p,r,delta=vals[s];v1,v0,ref=Q[p],Q[q],Rf[r];assert v1[:2]==v0[:2]==ref[:2]==(h,-1);assert delta==U(J(ref[2],v1[4],g))-U(J(ref[2],v0[4],g));reviews.append([i,k,wv,s,delta,int(a!=b),len(v1[5])+len(v0[5])+ref[3]])
  for s,z in c['admissions'].items():adm.append([i,k,wv,s,*z])
  for rec in c['records']:
   h,rt,g=rec['h'],rec['rt'],rec['goal'];b,p,z=rec['B'],rec['P'],rec['edit'];m=rec['menu'];rule=rec['rule'];ex=rec['extras'];assert not used.intersection([h,*ex]) and len(set([h,*ex]))==3;used.update([h,*ex]);rawinit=start[h][1];assert (ctx[h][0],ctx[h][1])==(rt,g) and rawinit[4:9]==[b,p,z,rule,ex];allnew.append((i,k,rt))
   def triple(ar,ref_id,t):
    ref=Rf[ref_id];assert ref[:2]==(h,t);res=[Q[ss] for ss in ar];assert all(l[:2]==(h,t) for l in res);assert [a[2] for a in res]==[m[b],m[p],m[p]];assert res[0][3] is None and res[1][3] is None
    if z:
     tm=z['t'];op=z['a'];to=z['b'];pp,ee=res[1:];touch=len(pp[6])>tm and pp[6][tm]==op
     assert ee[3]==[tm,op,to] and bool(ee[7])==touch
     if touch:assert pp[6][:tm]==ee[6][:tm] and ee[6][tm]==to
     else:assert pp[5]==ee[5] and pp[6]==ee[6] and ee[4]==pp[4]
    return res,ref,[J(ref[2],a[4],g) for a in res]
   def single(sid,rf,slot,t):
    a=Q[sid];r=Rf[rf];assert a[:2]==r[:2]==(h,t);assert a[2]==m[b if slot==0 else p];assert a[3]==([z['t'],z['a'],z['b']] if slot==2 and z else None)
    return J(r[2],a[4],g),len(a[5])+r[3]
   by={};anycf=None;branches=[];nat=[];ys=[]
   if not training:
    for a in rec['hold']:
     t,rr,*ii=a;seq,ref,y=triple(ii,rr,t);branches.append(seq);ys.append(y)
    rr,*ii=rec['natural'];_,_,nat=triple(ii,rr,-1)
   def extra(o,paid):
    if paid:
     ss,rr,yy=triple(o[:3],o[3],0);return sum(len(a[5]) for a in ss)+rr[3],yy,ss
    assert [v[0] for v in o]==ex;cost0=0
    for hh,slot,sid,r in o:
     a,rf=Q[sid],Rf[r];assert (hh,-1)==a[:2]==rf[:2];cost0+=len(a[5])+rf[3]
    return cost0,None,None
   for s in roles:
    q=rec['groups'][s];first=q['first'];pick=q['pick'];assert first==rawinit[9][s];observed,ns=single(q['sid'],q['ref'],first,-1);v1,ne=single(*q['revisit'],pick,1);assert observed==q['y0'] and v1==q['y1'];paired=q['paired'];offer=q['offer']
    assert bool(offer)==bool(z and not observed[2]);assert not paired or offer;assert not paired if s=='ordinary' else True
    if not q['failed']:assert not paired and pick==first
    rtm,ri=rout[h,s];ltm,li=lock[h,s];assert start[h][0]<rtm<ltm;assert ri[5:]==[first,q['sid'],q['ref'],offer,q['prob'],q['adv'],paired] and li[5:]==[pick,q['greedy'],q['extra'],q['alt']]
    npay,yp,seq0=extra(q['extra'],paired)
    if paired:assert q['obs'][0]==yp and q['alt']['follow']==max(range(3),key=lambda jj:U(yp[jj]))
    cf=q.get('cf')
    if cf:
     a0,zz=stage[h];assert a0>ltm and a0<first_t1[h] and zz[5]==cf;_,yo,sr=extra(cf['paid'],True);_,_,_=extra(cf['fresh'],False);ch=cf['choices'];assert ch['rich' if paired else 'fresh']==pick and ch['simple']==max(range(3),key=lambda jj:U(yo[jj]))
     tm,chan,sg=rule
     def sign(a,b):
      if len(a[5])<=tm or len(b[5])<=tm:return 0
      x,y=a[5][tm][0][chan],b[5][tm][0][chan];return 2+int(x>y)-int(x<y)
     anycf=dict(picks=ch,probe=[U(v) for v in yo],local=sign(sr[2],sr[1])==sg,trigger=int(sr[2][7]),changed=sr[2][5]!=sr[1][5],future_local=sum(sign(seq[2],seq[1])==sg for seq in branches)/4)
    refsteps=Rf[q['ref']][3]+Rf[q['revisit'][1]][3]+(Rf[q['extra'][3]][3] if paired else sum(Rf[v[3]][3] for v in q['extra']))
    by[s]=dict(first=first,pick=pick,initial=observed,second=v1,paired=paired,offer=offer,steps=[ns,npay,ne],actor_steps=ns+npay+ne-refsteps,ref_steps=refsteps,live=q['live'],nmem=q['nmem'],adv=q['adv'],p=q['prob'])
   if not training:
    assert len(ys)==4 and (anycf is not None)==by['feedback']['offer']
    f0=[[[U(y),y[2],y[1]] for y in trip] for trip in ys];dn=[sum(vv[2][5]!=vv[1][5] for vv in branches),sum(vv[2][7] is True for vv in branches),sum(vv[1][5]!=vv[0][5] for vv in branches)];dr=[np.asarray([[[int(vv[a][5]!=vv[b0][5]) for b0 in range(3)] for a in range(3)] for vv in branches]).mean(0).tolist()]
   else:f0=dn=dr=None
   rows.append(dict(i=i,k=k,w=wv,ph=ph,rt=rt,g=g,gr=by,cf=anycf,natural=nat,future=f0,physical=dn,paths=dr[0] if dr else None))
 assert cost==Counter(j(d/'usage.json')['native'])
 return str(d),rows,allnew,reviews,adm,cost
def main():
 root,out=[P/s for s in sys.argv[1:3]];out.mkdir();ex=j(root/'exit.json');assert ex['complete'];st=j(root/'start.json');seen=set();R=[];AL=[];AD=[];nc=Counter();sc=Counter()
 folders=sorted(g.parent for g in root.glob('[0-7]/*/usage.json'))
 with gzip.open(out/'roots.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f,ProcessPoolExecutor(6) as pool:
  for d,rows,ids,reviews,adm,cc in pool.map(aud_panel,folders,chunksize=2):
   nc.update(cc);sc.update(j(Path(d)/'usage.json')['screen']);assert len(set(ids))==len(ids) and not seen.intersection(ids);seen.update(ids);AL.extend(reviews);AD.extend(adm)
   for r in rows:f.write(enc(r)+'\n')
 for i in st['sources']:
  for k in 'UT':
   for s in roles:
    acts=[v for v in AD if v[0]==i and v[1]==k and v[3]==s];last=-1
    for _,_,w,_,tag,n,di,change,ad,kept in sorted(acts,key=lambda v:v[2]):
     match=[v for v in AL if v[0]==i and v[1]==k and v[3]==s and last<v[2]<=w];assert len(match)==n and sum(v[4] for v in match)==change and sum(v[5] for v in match)==di and bool(ad)==(change>0);last=w
 ext=Counter();up=Counter()
 for v in ex['workers']:ext.update(v['native']);up.update(v['screen'])
 assert ext==nc and sc==up;out.joinpath('audit.json').write_text(enc(dict(roots=len(seen),cost=nc,screen=sc,review_count=len(AL),admissions=AD,review_steps=dict((s,sum(v[6] for v in AL if v[3]==s)) for s in roles),review_num_per_group=len(AL)//4,workers=ex['workers'],wall=ex['wall'])),encoding='utf8')
 print(len(seen),nc)
if __name__=='__main__':main()

