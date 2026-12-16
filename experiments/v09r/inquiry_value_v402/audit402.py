"""Independent stored-outcome read. No training, policy implementation or simulator import."""
import os,json,sys,csv,gzip,math
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def u(r,y,g):return -1 if r&~y else int(bool((y&~r)&g))
def canon(v):return [v.index(t) for t in v]
def frag(a,b):return 'both' if a[0]!=b[0] and a[1]!=b[1] else 'early' if a[0]!=b[0] else 'late' if a[1]!=b[1] else 'same'
def typ(x):return 'generated' if isinstance(x[1],str) else 'inherited_reactive' if x[1]==1 else 'ordinary_late'
def replay(m,C,R,a,b,dy,y1,idx,first=True,second=True):
 m=np.array(m);C=np.array(C);R=np.array(R);ix=[v for v in range(1,len(m)) if idx[v]==v]
 if first:
  kd=C[:,a]-C[:,b];var=C[a,a]+C[b,b]-2*C[a,b]+R[a,a]+R[b,b]-2*R[a,b];C=C-np.outer(kd,kd)/var;m=m+kd*(dy-(m[a]-m[b]))/var
 p=int(ix[np.argmax(m[ix])]);d=m[p]-m[0];cv=C[p,p]+C[0,0]-2*C[p,0];rv=R[p,p]+R[0,0]-2*R[p,0];post=d+cv/(cv+rv)*(y1[p]-y1[0]-d) if second else d
 return p,int(p if post>0 else 0),float(d),float(post)
def panel(d):
 ph=d.name.split('_')[1];wave=int(d.name[:3]);i=int(d.parent.name);info={};outputs=[];normal=[];reviews=[];meta=[];total=Counter()
 F={k:j(d/(k+'_record.json')) for k in 'UT'};logged={k:[] for k in 'UT'}
 for seq,line in enumerate(gzip.open(d/'native.jsonl.gz','rt',encoding='utf8')):
  z=json.loads(line);logged[z[0]].append((seq,z))
 with np.load(d/'public_before.npz') as Z:
  for k in 'UT':
   c=Counter();st=Counter();A={};Raw={};Ref={};times={};caps={};obs={};ask={};nm={};cf={};seal={};frozen={};issued={};firstprefix={};D=F[k];oldids=Z[k+'_ids'];goals=Z[k+'_g'];legal=Z[k+'_legal'];o4=Z[k+'_o4'];doses={};otypes=Counter()
   for ix,z in logged[k]:
    _,stage,op=z[:3]
    if op=='context':
     h,rt,g,b,e,l=z[3:];assert h not in A and oldids[h]==rt and g==goals[h] and np.array_equal(l,legal[h]);A[h]=dict(rt=rt,g=g,b=b,e=e,legal=l)
    elif op=='tape':
     h,t,cut=z[3:6];assert cut==4 and (h,t) not in times;times[h,t]=ix
    elif op=='episode':
     sid,h,t,pr,fixed,bit,tr,su,dc,read=z[3:];assert sid not in Raw and sid not in Ref and A[h]['legal'][pr[0]] and (t<0 or (h,t) in times);assert 4<len(tr)==len(su) and su[4]==pr[0] and tr[4][0]+[tr[4][1]]==o4[h].tolist()
     if h in firstprefix:assert tr[:4]==firstprefix[h]
     else:firstprefix[h]=tr[:4]
     if dc:assert dc[0]>=5 and su[dc[0]]==dc[1]
     if fixed is not None:assert dc==fixed and not read and pr[1]==0
     if pr[1]==0 and fixed is None:assert dc is None and not read
     if read:
      assert [x[0] for x in read]==list(range(5,5+len(read)))
      if dc is not None:assert read[-1]==dc
     assert all(su[j]==(dc[1] if dc and dc[0]==j else tr[j][1]) for j in range(5,len(tr)));Raw[sid]=z;caps[sid]=ix;c.update(episodes=1,steps=len(tr));st[stage]+=1;st[stage+'/steps']+=len(tr)
    elif op=='ref':
     sid,h,t,x=z[3:];assert sid not in Raw and sid not in Ref and x[0]=='finished' and x[2]==k and x[3]==h and x[4]==A[h]['rt'];Ref[sid]=z;caps[sid]=ix;c.update(episodes=1,steps=len(x[8]),refs=1);st[stage]+=1;st[stage+'/steps']+=len(x[8])
    elif op=='issue_review':issued[z[3]]=ix,z
    elif op=='first_plan':frozen[z[3]]=ix,z
    elif op=='observed':
     h,sid,g,fail=z[3:];assert frozen[h][0]<caps[sid]<ix and frozen[h][1][4]==Raw[sid][6] and fail==notgoal(Raw[sid][8],g);obs[h]=ix,z
    elif op=='issue':
     h=z[3];assert obs[h][0]<ix and obs[h][1][6];ask[h]=ix,z
    elif op=='nominate':nm[z[3],z[4]]=ix,z
    elif op=='keep':cf[z[3],z[4]]=ix,z
    elif op=='lock':seal[z[3]]=ix,z
   assert c==Counter(D['cost']);total.update(c)
   for h,rr,v0,v1,dd in D['reviews']:
    q=issued[h][1];r=Ref[rr][6][7];assert q[4:6]==[Raw[v0][6],Raw[v1][6]] and issued[h][0]<min(caps[v0],caps[v1],caps[rr]) and dd==u(r,Raw[v1][8],A[h]['g'])-u(r,Raw[v0][8],A[h]['g'])
   for h,slot,menu,ref,sid,val in D['ordinary']:
    assert Raw[sid][6]==menu[slot] and val==u(Ref[ref][6][7],Raw[sid][8],A[h]['g'])
   if ph=='practice':
    olds={z[1][6] for z in issued.values()};cands={z[1][7] for z in issued.values()};assert len(olds)==len(cands)==1;reviews.append([i,k,wave,olds.pop(),cands.pop(),sum(v[-1] for v in D['reviews']),len(D['reviews']),D['adoption']])
   for s in D['normal']:
    h=s['h'];r=Raw[s['sid']];rr=Ref[s['ref']][6];assert (h,s['rt'],s['g'],r[8])==(r[4],A[h]['rt'],A[h]['g'],s['experienced_bit']);assert s['failure']==obs[h][1][6] and s['scheme']==r[6] and rr[4]==s['rt'];assert (h in ask)==s['failure'];val=u(rr[7],r[8],s['g'])
    if ph=='practice':assert s['normal_u']==val
    opts={}
    for n,(sid,yy,prog) in s['compare'].items():
     a0=Raw[sid];assert yy==u(rr[7],a0[8],s['g']) and prog==a0[6] and a0[4:6]==[h,-1];opts[n]=[yy,int(bool(s['g']&a0[8])),prog,a0[9]!=r[9],a0[11]]
    normal.append(dict(source=i,k=k,ph=ph,w=wave,rt=s['rt'],h=h,fail=s['failure'],goal=s['g'],start=s['scheme'],which=frozen[h][1][5],value=val,cmp=opts,real_late=r[11]))
   assert len(ask)==len(D['failures']) and len(obs)==len(D['normal']);assert abs(D['rootmass']-(len(ask) if ph=='practice' else 0))<1e-5
   for z in D['failures']:
    h=z['h'];plans=z['plans'];can=canon(plans);vv=np.array(z['table']);q=z['qs'];pairs=z['pairs'];ix0,v0=ask[h];assert can==z['alias'] and v0[4]==z['actual'] and v0[5]==plans and pairs==[[a,b] for a in range(7) if can[a]==a for b in range(a) if can[b]==b] and ix0<times[h,0];X=z['x'];assert np.isfinite(X).all();g=A[h]['g'];m,C,R=map(np.array,[z['prior'],z['C'],z['R']]);new=vv[2:];avg=new.mean(0);refseq=[];ids=[]
    for t,rs in enumerate(z['receipts']):
     ref=Ref[rs[0]];assert ref[4:6]==[h,t];rv=ref[6][7];rid=rs[1:];ids.append(rid);refseq.append(rs[0]);assert len(set(rid))==len(set(can)) and all(rid[a]==rid[can[a]] for a in range(7))
     for a,sid in enumerate(rid):
      row=Raw[sid];assert row[4:8]==[h,t,plans[a],None] and vv[t,a]==u(rv,row[8],g)
    pk=[];pn=[];shrink=[];logical={};changed_actual={};mg={};pf={}
    for qi,(a,b) in enumerate(pairs):
     dy=vv[0,a]-vv[0,b];p,keep,mu,po=replay(m,C,R,a,b,dy,vv[1],can);pk.append(keep);pn.append(p);shrink.append(po-mu)
    assert pk==z['uniform_keepers'] and pn==z['uniform_nominees'];assert q['learned']==int(np.argmax(z['qvalue'])) and q['information']==int(np.argmax(z['info'])) and q['myopic']==int(np.argmax(z['myopic']))
    if ph=='practice':
     t0=z['target'];idx=np.asarray(pk);base=t0['counterbaseline'];assert pk==t0['keep'] and pn==t0['nom'] and np.array_equal(vv[2,idx]-vv[2,base],t0['gain']) and np.array_equal(idx!=base,t0['changed'])
    if z['probe']:
     base,other,rf,t,act,dy=z['probe'];assert Raw[base][9][:t]==Raw[other][9][:t] and Raw[other][7]==[t,act] and dy==u(Ref[rf][6][7],Raw[other][8],g)-u(Ref[rf][6][7],Raw[base][8],g);c['paid_discovery']+=1
    for n,i0 in q.items():
     a,b=pairs[i0];dy=vv[0,a]-vv[0,b];p,keep,ms,mt=replay(m,C,R,a,b,dy,vv[1],can,first=n not in ('confirm_only','unread'),second=n not in ('unread','first_only'));nx,nom=nm[h,n];cx,co=cf[h,n];fs,locked=seal[h];assert nom[5:12]==[a,b,refseq[0],ids[0][a],ids[0][b],dy,p] and abs(nom[12]-ms)<1e-6 and max(caps[x] for x in nom[7:10])<nx<times[h,1]
     assert co[5:11]==[p,refseq[1],ids[1][p],ids[1][0],vv[1,p]-vv[1,0],keep] and max(caps[x] for x in co[6:9])<cx<fs<times[h,2];assert locked[4][n]==z['kept'][n]==keep and locked[5][n]==z['nom'][n]==p and abs(mt-z['post'][n])<1e-6
     logical[n]=sum(len(Raw[s][9]) for s in (ids[0][a],ids[0][b],ids[1][p],ids[1][0]))+sum(len(Ref[s][6][8]) for s in refseq[:2]);changed_actual[n]=sum(Raw[rid[keep]][9]!=Raw[rid[0]][9] for rid in ids[2:]);mg[n]=float(avg[keep]-avg[0]);pf[n]=float(mt)
    y0,vref=z['kept']['learned'],z['kept']['unread'];ranks=np.asarray(z['qvalue']);un=avg[pk].mean()-avg[0];mu0=float((avg[pk].max()-avg[0]));gp=np.asarray([avg[p]-avg[z['kept']['confirm_only']] for p in pk]);pred=ranks-ranks.mean()
    genuine=[z['kept'][v] for v in ('learned','random','confirm_only','unread')];chg={role:sum(Raw[rid[z['kept']['learned']]][9]!=Raw[rid[ch]][9] for rid in ids[2:]) for role,ch in z['kept'].items()}
    prog=plans[y0];nnew=can[6];generated_gain=float(avg[6]-avg[5]);generated_dc=sum(Raw[rid[6]][11] is not None for rid in ids[2:]);generated_phys=sum(Raw[rid[6]][9]!=Raw[rid[5]][9] for rid in ids[2:]);gint=(avg[4]-avg[2])-(avg[3]-avg[1])
    outputs.append(dict(source=i,k=k,ph=ph,w=wave,rt=z['root'],h=h,g=g,actual_bit=Raw[z['actual']][8],first=z['plans'][0],plans=plans,parent=frozen[h][1][5],pairs=pairs,qs=q,nom=z['nom'],kept=z['kept'],pre=z['pre_keep'],post=pf,prior=m.tolist(),avg=avg.tolist(),right_q_root=gp.tolist(),qpred=ranks.tolist(),mask_keep=pk,mask_nom=pn,deltas=mg,logical=logical,phys=changed_actual,vslearn_phys=chg,uniform_gain=float(un),hindsight_ceiling=mu0,question_policies=len(set(pk)),informative_values=len(set(avg[pk])),credit_corr_cross=float(np.mean(pred*(gp-gp.mean()))),credit_var=[float(np.mean(pred**2)),float(np.var(gp))],trial_y=vv[:2].tolist(),future=new.tolist(),held=len(new),learn_question=frag(*[plans[t] for t in pairs[q['learned']]]),learn_adopt=frag(plans[0],prog),learn_physical=chg['unread'],gen_gain=generated_gain,gen_active=generated_dc,gen_phys=generated_phys,gen_id=plans[6][1],interaction=float(gint),fallback=frag(plans[0],plans[z['kept']['confirm_only']]),selected_proc=D['chosen_before_blind']))
   meta.append(dict(source=i,k=k,ph=ph,w=wave,channels=dict(st),n=len(obs),failures=len(ask),generator=D['tree'],probes=c['paid_discovery'],review=len(D['reviews']),ordinary=len(D['ordinary'])))
  assert total==Counter(j(d/'cost.json')['native'])
 return ph,dict(total),outputs,normal,reviews,meta
def notgoal(bit,g):return not bool(bit&g)
def main():
 r=P/sys.argv[1];o=P/sys.argv[2];o.mkdir();start=j(r/'start.json');ex=j(r/'exit.json');assert ex['complete'];C=start['cfg'];w=ex['waves'];sur=C['sources'];ds=[d.parent for d in r.glob('[0-7]/*/cost.json')];assert len(ds)==len(sur)*(w+C['ntrial']+C['nblind']);tot=defaultdict(Counter);bs=defaultdict(list);root=defaultdict(set);met=[];normalC=Counter();failC=Counter();ad=0;rev=0;observed=defaultdict(dict);trial=defaultdict(Counter)
 with ProcessPoolExecutor(max_workers=min(4,len(sur))) as pool,gzip.open(o/'independent_cases.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fc,gzip.open(o/'all_episodes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fa:
  for ph,ct,z,n,review,m in pool.map(panel,sorted(ds)):
   tot[ph].update(ct);met+=m
   for c in z:
    if ph=='trial':
     for role,delta in c['deltas'].items():trial[c['source'],c['k']][role]+=delta
    fc.write(json.dumps(c,separators=(',',':'))+'\n');failC[ph]+=1
   for c in n:
    key=c['source'],c['k'],c['ph'];assert c['rt'] not in root[key];root[key].add(c['rt']);observed[key].setdefault(c['w'],set()).add(c['which']);normalC[ph]+=1;fa.write(json.dumps(c,separators=(',',':'))+'\n')
   for i,k,ww,inc,cand,dd,nn,v in review:bs[i,k].append((ww,inc,cand,dd,nn,v))
 for ph,counts in tot.items():assert counts==Counter(ex['cost'][ph])
 for i in sur:
  s=j(r/str(i)/'before_blind.json')
  for k in 'UT':
   assert all(not root[i,k,a]&root[i,k,b] for a,b in [('practice','trial'),('practice','blind'),('trial','blind')]);v=trial[i,k];assert all(v[nm]==vv for nm,vv in s['trial'][k].items());assert s['chosen'][k]==max(('learned','random','information','myopic','confirm_only','never'),key=lambda n:v[n])
   old='original';ts=sorted(bs[i,k]);d=nn=0
   for ww,inc,cand,dv,n,v in ts:
    assert inc==old and observed[i,k,'practice'][ww]=={old};d+=dv;nn+=n
    if v:
     assert (d>0)==v['adopted'] and v['n']==nn and v['diff']==d and v['before']==old and v['candidate']==cand;old=cand if d>0 else old;assert v['after']==old;d=nn=0;ad+=v['adopted'];rev+=1
   assert all(vv=={old} for ph in ('trial','blind') for vv in observed[i,k,ph].values())
 with (o/'evidence.json').open('x',encoding='utf8') as f:json.dump(dict(waves=w,seconds=ex['seconds'],wall=ex['wall'],cnt=tot,panels=len(ds),normal=normalC,failures=failC,adopted=ad,reviewed=rev,panels_info=met),f,separators=(',',':'))
 print(len(ds),'panels; native',dict(tot),'whole',ad,'/',rev,flush=True)
if __name__=='__main__':main()
