"""Independent audit, using only raw public observations, requests, terminations and recorded chronological receipts. No native/actor/learner imports."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json,gzip,sys,numpy as np
P=Path(__file__).resolve().parent
SEN=(1,3,4,5,6)
def j(p):return json.loads(p.read_bytes())
def vu(ref,y,g):return -1 if ref&~y else int(bool((y&~ref)&g))
def evt(l,r,c):
 t=5+c//5;k=SEN[c%5]
 if min(len(l),len(r))<=t:return 0
 d=l[t][0][k]-r[t][0][k];return 2+int(d>0)-int(d<0)
def eventvec(l,r):
 a=np.zeros((9,5),'B');n=min(len(l),len(r))-5
 if n>0:a[:n]=(2+np.sign(np.array([v[0] for v in l[5:5+n]])[:,SEN]-np.array([v[0] for v in r[5:5+n]])[:,SEN])).astype('B')
 return a.ravel()
def ident(m):
 ids={};return [ids.setdefault(tuple(p),i) for i,p in enumerate(m)]
def typ(m):return np.array([[a,b if isinstance(b,int) else 2] for a,b in m],'b')
def proper(p,obs,sg):
 x=np.array(p);assert abs(x.sum()-1)<1e-6 and np.all(x>=0);yy=np.eye(4)[obs];return [float(np.mean((x[sg]-(np.asarray(obs)==sg))**2)),float(np.mean(((x-yy)**2).sum(1)))]
def panel(d):
 i=int(d.parent.name);ws,ph=d.name.split('_');w=int(ws);ev=list(map(json.loads,gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8')));N=[];C=[];past=[];donors=[];rev=[];ct=Counter();us=j(d/'usage.json');n_non=Counter();learn_info={}
 for k in 'UT':
  rec=j(d/(k+'_cases.json'));r={};f={};at={};lines=defaultdict(dict);stored={};rk=Counter()
  for t,v in enumerate(ev):
   if v[0]!=k:continue
   tag=v[2]
   if tag=='episode':
    r[v[3]]=v;at[v[3]]=t;rk.update(episodes=1,steps=len(v[9]));assert len(v[9])==len(v[10]) and len(v[9])>=5 and v[10][4]==v[6][0] and v[7] is None
   elif tag=='ref':f[v[3]]=v;at[v[3]]=t;rk.update(episodes=1,refs=1,steps=len(v[6][8]))
   elif tag in ('act','observed','nom','lock','investigate','compare_start'):lines[v[3]][tag]=t,v
   elif tag=='questions':lines[v[3]][tag,v[4]]=t,v
   elif tag=='revised':lines[v[3]][tag,v[4],v[5]]=t,v
  assert rk==Counter(rec['cost']);ct.update(rk)
  for h,old,new,rf,rs,rn,dy in rec['reviews']:
   l,v=lines[h]['compare_start'];assert v[4:6]==[old,new] and r[rs][6]==v[8][v[6]] and r[rn][6]==v[8][v[7]] and l<min(at[x] for x in (rf,rs,rn));g=f[rf][6][4];stored[h]=[r[rs][8],r[rn][8],f[rf][6][7],dy]
  # goals and public root IDs from native context. The reference raw row includes a root, not a goal.
  pub={v[3]:v for v in ev if v[0]==k and v[2]=='context'}
  for h,(a,b,rr,dd) in stored.items():assert dd==vu(rr,b,pub[h][5])-vu(rr,a,pub[h][5])
  if ph=='practice':
   v=rec['reviews'][0];rev.append((i,k,w,v[1],v[2],sum(z[-1] for z in rec['reviews']),len(rec['reviews']),rec['adoption']))
  al={v['h']:v for v in rec['failures']}
  for n in rec['samples']:
   h=n['h'];ctx=pub[h];g=n['g'];rt=n['root'];ar=n['sid'];start=r[ar];a,v=lines[h]['act'];b,o=lines[h]['observed'];fail=not bool(start[8]&g);assert a<at[ar]<b and v[6][v[5]]==start[6]==v[7] and v[4]==n['policy'] and v[5]==n['slot'] and o[4:]==[ar,n['bit'],g,fail];assert (h in al)==n['diagnosed']==fail==(('investigate' in lines[h]));assert [rt,g]==ctx[4:6] and start[4:6]==[h,-1] and start[8]==n['bit'];rf=f[n['ref']];assert rf[4:6]==[h,-1] and rf[6][4]==rt and vu(rf[6][7],start[8],g)==n['val']
   cmp={}
   for name,(slot,sid,y,bit) in n['comp'].items():
    assert r[sid][6]==v[6][slot] and r[sid][8]==bit and y==vu(rf[6][7],bit,g);cmp[name]=[y,int(bool(bit&g)),r[sid][9]!=start[9]]
   N.append(dict(i=i,k=k,ph=ph,w=w,root=rt,fail=fail,default=n['policy'],utility=n['val'],comp=cmp))
  for h,z in al.items():
   lin=lines[h];rt=z['rt'];g=z['goal'];me=z['menu'];can=ident(me);orig=r[z['orig']];atq,iv=lin['investigate'];assert lin['observed'][0]<atq and iv[4:]==[rt,can,z['nearest'],z['randoms'],z['anticipated'],z['beta']];q=z['Q'];sent=z['sent'];names=list(z['nom']);look=[];TT=[];HH=[];future=[]
   def bank(ids,t):
    ff=f[ids[0]];assert ff[4:6]==[h,t] and ff[6][4]==rt and len(set(ids[1:]))==len(set(can));yb=ff[6][7];v=[];hh=[];rr=r[ids[1]][9]
    for a,sid in enumerate(ids[1:]):
     p=r[sid];assert p[4:8]==[h,t,me[a],None] and p[9][:4]==orig[9][:4] and p[9][4][:2]==orig[9][4][:2] and sid==ids[1+can[a]];v.append(vu(yb,p[8],g));hh.append(eventvec(p[9],rr))
    return np.array(v,'b'),np.stack(hh)
   lock,lr=lin['lock'];nomline,np0=lin['nom'];assert lr[4:]==[z['nom'],z['confirm'],z['dy2'],z['keep'],z['margin']] and np0[4]==z['nom']
   if ph=='practice':
    for t,ids in enumerate(z['tuition']):
     Y,H=bank(ids,t);TT.append(Y);HH.append(H)
   else:assert not z['tuition']
   for t,ids in enumerate(z['heldids'],3):
    assert lock<min(at[sid] for sid in ids);Y,H=bank(ids,t);assert np.array_equal(Y,z['held'][t-3]);TT.append(Y);HH.append(H);future.append(ids)
   yt=np.asarray(z['held']);hf=np.stack(HH[-4:]);deltas=yt-yt[:,:1];where=[];don=[]
   for step,out in enumerate(q):
    qi,announce=lin['questions',step];assert announce[4]==step and atq<qi
    if step:assert max(lin['revised',0,n][0] for n in names)<qi
    data={}
    for n in names:
     s=out[n];a,c,sg=s['j'],s['c'],s['s'];assert can[a]==a and a!=0 and sg in (1,3) and announce[5][n]==[a,c,sg,s['prior']];rf,ls,rs=s['receipt'];assert f[rf][4:6]==[h,step] and r[ls][4:7]==[h,step,me[a]] and r[rs][4:7]==[h,step,me[0]];cur=f[rf][6][7];dy=vu(cur,r[ls][8],g)-vu(cur,r[rs][8],g);label=evt(r[ls][9],r[rs][9],c);assert s['dy']==dy and s['observed']==label;ri,rr=lin['revised',step,n];assert qi<min(at[v] for v in (rf,ls,rs))<=max(at[v] for v in (rf,ls,rs))<ri<nomline and rr[6:]==[a,c,dy,label,s['used'],s['donor'],s['provisional'],s['expect']];assert s['provisional']==int(max((j for j in range(1,7) if can[j]==j),key=lambda j:s['expect'][j]))
     if n in ('verified','random_facts','process_only','no_final_receipt'):assert s['used']==label
     if n in ('same_scalar','solo_scalar','random_practice'):assert s['used'] is None
     if n=='other_history':
      if s['donor'] is None:assert s['used'] is None
      else:don.append([*s['donor'],step,a,c,dy,s['used']]);assert s['donor'][0] in z['nearest']
     if n in ('same_scalar','other_history','no_final_receipt'):assert (a,c,sg)==tuple(out['verified'][key] for key in ('j','c','s'))
     nh=hf[:,a,c].tolist();sentobs=hf[:,sent[0],sent[1]].tolist();tpre=s['transfer_pre'];tpost=s['transfer_after'];targetsign=1 if tpre[1]>tpre[3] else 3
     data[n]=dict(j=a,c=c,s=sg,p=s['prior'],post=s['updated'],label=label,dy=dy,used=s['used'],don=s['donor'],tested=nh,before=proper(s['prior'],nh,sg),after=proper(s['updated'],nh,sg),tr0=proper(tpre,sentobs,targetsign),tr1=proper(tpost,sentobs,targetsign),held_rate=float(np.mean(np.array(nh)==sg)),same_as_sentinel=[a,c]==sent,provisional=s['provisional'],sensor=SEN[c%5],tick=5+c//5,steps=sum(len(r[x][9]) for x in (ls,rs))+len(f[rf][6][8]),sid=ls)
    where.append(data)
   mg={};steps={};phys={};cf={};cf_nom=z['nom'];keep=z['keep'];prekeep={};act_ch={}
   for n,p in cf_nom.items():
    assert q[1][n]['provisional']==p;rf,ls,rs=z['confirm'][n];assert f[rf][4:6]==[h,2] and r[ls][4:7]==[h,2,me[p]] and r[rs][4:7]==[h,2,me[0]] and nomline<min(at[v] for v in (rf,ls,rs))<=max(at[v] for v in (rf,ls,rs))<lock;cur=f[rf][6][7];dv=vu(cur,r[ls][8],g)-vu(cur,r[rs][8],g);assert dv==z['dy2'][n] and keep[n]==(p if z['margin'][n]>0 else 0);prior=np.array(q[1][n]['expect']);prekeep[n]=int(p if prior[p]>prior[0] else 0)
    mg[n]=float(deltas[:,keep[n]].mean());steps[n]=where[0][n]['steps']+where[1][n]['steps']+len(f[rf][6][8])+len(r[ls][9])+len(r[rs][9]);phys[n]=sum(r[t[1+keep[n]]][9]!=r[t[1]][9] for t in future);act_ch[n]=sum(r[t[1+keep[n]]][9]!=r[t[1+keep['verified']]][9] for t in future);cf[n]=dv
   assert keep['no_final_receipt']==prekeep['verified'] and cf_nom['no_final_receipt']==cf_nom['verified']
   if ph=='practice':
    assert len(TT)==7;U=np.stack(TT);past.append((i,k,rt,w,typ(me),U-U[:,:1],np.stack(HH),np.array(z['nearest'],dtype='int64'),don))
   else:past.append((i,k,rt,-1,typ(me),None,None,np.array(z['nearest'],dtype='int64'),don))
   n_non[k]+=len(don)
   C.append(dict(i=i,k=k,ph=ph,w=w,root=rt,g=g,bit=orig[8],menu=me,q=where,anticipate=z['anticipated'],nom=cf_nom,keep=keep,prekeep=prekeep,confirm=cf,gain=mg,steps=steps,physical=phys,vsverified=act_ch,second_actual_vs_solo=r[where[1]['verified']['sid']][9]!=r[where[1]['solo_scalar']['sid']][9],beta=z['beta'],elected=z['elected']))
 assert ct==Counter(us['native']);return ph,ct,us['upstream'],N,C,past,rev
def main():
 inp=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();ee=j(inp/'exit.json');assert ee['complete'];meta=j(inp/'start.json')['cfg'];S=meta['sources'];ds=sorted(q.parent for q in inp.glob('[0-7]/*/usage.json'));assert len(ds)==len(S)*(ee['waves']+meta['ntrial']+meta['nblind']);nt=defaultdict(Counter);up=defaultdict(Counter);db={};later=[];comp=defaultdict(list);ad=Counter();stats=defaultdict(Counter);normalsets=defaultdict(set);defs=defaultdict(dict);elect=defaultdict(Counter)
 with ProcessPoolExecutor(min(4,len(S))) as ex,gzip.open(out/'episodes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fn,gzip.open(out/'cases.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for ph,c,u,n,rows,past,rv in ex.map(panel,ds):
   nt[ph].update(c);up[ph].update(u)
   for z in n:
    ky=z['i'],z['k'],ph;assert z['root'] not in normalsets[ky];normalsets[ky].add(z['root']);defs[ky].setdefault(z['w'],set()).add(z['default']);stats[ph]['ordinary']+=1;stats[ph]['success' if not z['fail'] else 'failure']+=1;fn.write(json.dumps(z,separators=(',',':'))+'\n')
   for z in rows:
    if ph=='trial':
     for k,delta in z['gain'].items():elect[z['i'],z['k']][k]+=delta
    f.write(json.dumps(z,separators=(',',':'))+'\n')
   for i,k,rt,w,g,U,H,ix,don in past:
    if U is not None:db[i,k,rt]=w,g,U,H
    later.append((i,k,w,g,ix,don))
   for i,k,*v in rv:comp[i,k].append(v)
 assert all(nt[p]==Counter(ee['cost'][p]) for p in nt)
 nd=0
 for i,k,w,g,ix,don in later:
  for rt in ix:assert (i,k,int(rt)) in db and (w<0 or db[i,k,int(rt)][0]<w)
  for rt,t,step,a,c,dy,s in don:
   past,gg,U,H=db[i,k,rt];assert t in ((0,3),(1,4))[step] and (w<0 or past<w) and np.array_equal(g[[0,a]],gg[[0,a]]) and int(U[t,a])==dy and int(H[t,a,c])==s;nd+=1
 for i in S:
  freeze=j(inp/str(i)/'trial_election.json')
  for k in 'UT':
   base='V402';d=nc=0
   for w,old,new,dd,n,decision in sorted(comp[i,k]):
    assert base==old and defs[i,k,'practice'][w]=={old};d+=dd;nc+=n
    if decision is not None:
     a,b,v,num,win,out0=decision;assert (a,b,v,num,win)==(old,new,d,nc,d>0);base=new if win else old;assert out0==base;ad['review']+=1;ad['adopt']+=int(win);d=nc=0
   for ph in ('trial','blind'):assert all(s=={base} for s in defs[i,k,ph].values())
   for p,q in [('practice','trial'),('practice','blind'),('trial','blind')]:assert not normalsets[i,k,p]&normalsets[i,k,q]
   sums=elect[i,k];assert all(sums[n]==v for n,v in freeze['sums'][k].items());assert freeze['pick'][k]==max(('verified','same_scalar','other_history','solo_scalar','random_practice','random_facts','process_only','keep_original'),key=lambda n:sums[n])
 text=dict(panels=len(ds),seconds=ee['seconds'],wall=ee['wall'],waves=ee['waves'],stats=stats,admissions=ad,native=nt,upstream=up,matched_donor_reads=nd)
 (out/'audit.json').write_text(json.dumps(text,separators=(',',':')),encoding='utf8');print(text,flush=True)
if __name__=='__main__':main()

