"""Independent from trainer/plant. Recompute decisions' consequences from stored factual rollouts; no optimisation."""
import json,gzip,math,sys,csv,os,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def u(ref,bit,g):return -1 if ref&~bit else int(bool(g&bit&~ref))
def sig(x):return (x>0)-(x<0)
def recv(l,r,y,cut):
 t=next((i for i,(v,w) in enumerate(zip(l[12],r[12])) if v[2]!=w[2]),None)
 if t is None:assert l[12]==r[12] and y==0
 return [y,int(t is not None),int(t is not None and t>cut)]
def phase(d):return d.name.split('_')[1]
def check_panel(d):
 ph=phase(d);src=int(d.parent.name);series={k:[] for k in 'UT'};C=Counter();arts=[];whole=[];cases=[];adopt=[];ww=int(d.name[:3])
 with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
  for i,l in enumerate(f):row=json.loads(l);series[row[0]].append((i,row))
 for k,events in series.items():
  D=j(d/(k+'_evidence.json'));I=j(d/(k+'_inputs.json'));A={};R={};Z={};W={};Q={};N={};locked={};st=Counter();fund=None;sched={};live=None;exp={};totals=Counter()
  for ix,y in events:
   kind=y[2];stage=y[1]
   if kind in ('anchor','miss'):
    aid,h,rt,b,g,e,wh=y[3:10];assert rt==I['roots'][h] and g==I['g'][h] and I['legal'][h][e];C['prefixes']+=1
    if kind=='miss':C['missing_prefix']+=1;C['prefix_steps']+=len(y[10]);assert len(y[10])==len(y[11]);continue
    cut,frame,req,did,source=y[10:15];C['prefix_steps']+=cut;assert cut==len(req)==len(did) and aid not in A and (wh==0 or wh==cut);A[aid]=(h,rt,g,cut,frame,req,did,e)
    if source is not None:
     srcrow=R[source];assert srcrow[6]==rt and srcrow[12][cut][0]+[srcrow[12][cut][1]]==frame and req==srcrow[13][:cut] and did==[v[2] for v in srcrow[12][:cut]];assert source in exp;C['experienced_prefixes']+=1
   elif kind=='tape':
    aid,t,t0=y[3:6];assert A[aid][3]==t0 and (aid,t) not in sched;sched[(aid,t)]=(ix,y[6])
   elif kind=='begin':assert live is None;live=y
   elif kind=='end':
    sid,aid,h,rt,t,kind0,plan,tag,end,tr,sub,dc,cards=y[3:];assert sid not in R and len(tr)==len(sub)>0 and all(v[0][0]==l for l,v in enumerate(tr));R[sid]=y;C['episodes']+=1;C['steps']+=len(tr);st[stage]+=1;st['step/'+stage]+=len(tr);h0,rt0,g,cut,fr,req,did,e=A[aid];assert (h,rt)==(h0,rt0)
    if t>=0:assert (aid,t) in sched
    if kind0=='ref':assert live is None;C['references']+=1;continue
    assert live[3:8]==[aid,t,kind0,plan,tag];live=None
    assert tr[cut][0]+[tr[cut][1]]==fr and sub[:cut]==req and [v[2] for v in tr[:cut]]==did and sub[4]==e
    if dc is not None:assert dc[0]>=cut and sub[dc[0]]==dc[1]
    for step in range(cut,len(tr)):assert sub[step]==(dc[1] if dc is not None and step==dc[0] else tr[step][1])
    if kind0=='option' and plan<4:assert dc==[cut,plan] and plan!=fr[9]
    if kind0=='option' and plan==4:assert not cards and dc is None
    if kind0=='option' and plan==5:assert (not dc or dc[0]>cut) and (not cards or cards[0][0]==cut+1)
    if kind0=='fixed':assert (dc==plan) if cut<=plan[0]<len(tr) else (dc is None)
   elif kind=='experienced':
    aid,r,z,hit=y[3:];assert hit==bool(R[z][11]&A[aid][2]);exp[z]=aid
   elif kind=='whole':
    aid,h,tag,ref,roles=y[3:];g=A[aid][2];rt=A[aid][1];assert ref in R
    for nm,(sid,v) in roles.items():assert R[sid][6:8]==R[ref][6:8] and v==u(R[ref][11],R[sid][11],g)
    W[h]=roles;f=roles['first_only'];bits=R[f[0]][11];base=f[1]
    if ph!='practice' or 'incumbent' in roles:
     for nm,(sid,uu) in roles.items():
      z=R[sid];whole.append([src,ph,ww,k,h,rt,nm,uu,base,uu-base,int(bool(z[11]&g)),int(bool(bits&g)),z[14] is not None,len(z[12]),not bool(R[ref][11]&~z[11])])
    if ph=='blind':
     nm=j(d.parent/'selection_before_blind.json')['selected'][k];sid,uu=roles[nm];z=R[sid];whole.append([src,ph,ww,k,h,rt,'selected',uu,base,uu-base,int(bool(z[11]&g)),int(bool(bits&g)),z[14] is not None,len(z[12]),not bool(R[ref][11]&~z[11])])
   elif kind=='question':Q[y[3]]=(ix,y)
   elif kind=='slate':
    aid,t,ref,ids,v,tag=y[3:];g=A[aid][2];assert (aid,t) not in Z and ids[A[aid][4][9]]==ids[4] and len(set(ids))==5 and R[ref][8]=='ref' and all(R[s][4]==aid and R[s][7]==t for s in [ref,*ids]);assert [u(R[ref][11],R[s][11],g) for s in ids]==v;Z[aid,t]=(ix,ref,ids,v);C['complete_slates']+=1
   elif kind=='dense':
    aid,t,ref,close,mat=y[3:];rr=R[close];cut=A[aid][3];assert len(mat)==len(rr[12])-cut
    observed_wait=R[Z[aid,t][2][5]];chosen_schedule=observed_wait[14];equivalent=R[mat[chosen_schedule[0]-cut][chosen_schedule[1]]] if chosen_schedule else rr;assert observed_wait[11:14]==equivalent[11:14];C['wait_routing_grounded']+=1;C['wait_routing_changed_request']+=chosen_schedule is not None
    for i,row in enumerate(mat,cut):
     assert row[rr[12][i][1]]==close
     for action,n in enumerate(row):
      arm=R[n];assert arm[6:8]==rr[6:8] and arm[12][:i]==rr[12][:i] and arm[12][i][:2]==rr[12][i][:2];assert arm[13][i]==action;C['grounded_tree_edges']+=1
   elif kind=='nominate':N[y[3],y[4]]=(ix,y)
   elif kind=='locked':locked[y[3]]=(ix,y)
   elif kind=='funded':fund=y[3:]
  assert live is None and len(W)==len(D['full'])
  for h,roles in D['full']:
   assert W[h]=={n:q for n,q in roles.items() if n!='selected'}
   for nm,(sid,val) in W[h].items():totals[nm]+=val-W[h]['first_only'][1]
   if 'selected' in roles:assert roles['selected']==roles[j(d.parent/'selection_before_blind.json')['selected'][k]]
  assert dict(totals)==D['whole_gains']
  if ph=='practice':
   cr=D['spent'];assert fund[0]==fund[1]==cr==st['equal_episode_ordinary'] and fund[2]==D['ordinary']
   diagnostic=['experienced','first_experiment','independent_confirmation','later_outcomes'];assert sum(st[n] for n in diagnostic)==cr
   for aid,op,ref,sid,v in D['ordinary']:
    assert R[sid][4]==aid and R[sid][9]==op and R[sid][7]==R[ref][7] and u(R[ref][11],R[sid][11],A[aid][2])==v
   C[k+'/paired_credits']+=cr;C[k+'/ordinary_credits']+=cr;C[k+'/ordinary_steps']+=st['step/equal_episode_ordinary'];C[k+'/paired_steps']+=sum(st['step/'+n] for n in diagnostic)
   C['ordinary_single_returns']+=len(fund[2])
  if D['admission'] is not None:adopt.append([src,k,ww,D['admission']])
  C[k+'/whole_scheduled']+=len(I['full']);C[k+'/whole_eligible']+=len(W);C['prospective_families']+=len(D['cases'])
  for c in D['cases']:
   aid=c['anchor'];h,rt,g,cut,fr,req,did,e=A[aid];n=fr[9];assert [h,rt,cut,n]==[c['h'],c['root'],c['cut'],c['nominal']];mem=c['memroot'];assert len(mem)==len(set(mem)) and rt not in mem and len(mem)>0;qq=Q[aid];lock=locked[aid];assert qq[1][5:7]==[c['q'],c['qrand']] and c['prior']==qq[1][9] and mem==qq[1][11] and lock[1][4]==c['chosen']
   rank={int(p):tuple(vv) for p,vv in qq[1][7].items()};assert c['q']==max(rank,key=rank.get) and len(rank)==3
   ss=[Z[aid,t] for t in range(len(c['raw_slates']))];assert [[s[1],s[2]] for s in ss]==c['raw_slates'] and qq[0]<sched[aid,0][0]<ss[0][0] and ss[1][0]<lock[0]<sched[aid,2][0]
   v=[[u0-s[3][4] for u0 in s[3]] for s in ss];assert v[0:2]==c['joint'] and v[2:]==c['future'];f=v[2:];m=len(f);q=c['q'];best=max([t for t in range(4) if t!=n],key=lambda a:c['prior'][a]);sel=c['chosen'];pa=c['plans']['adaptive']
   for nm,p in c['plans'].items():
    dnr=p['where'];assert (dnr!=aid) if nm=='foreign' else (dnr==aid)
    if dnr!=aid:assert A[dnr][2]==g and A[dnr][4][9]==n
    dq=p['q'];nom=p['nom'];si=Z[dnr,0];ref,ids,Y=si[1:];assert p['probe_ids']==[ref,ids[dq],ids[5]] and p['probe']==recv(R[ids[dq]],R[ids[5]],Y[dq]-Y[5],A[dnr][3]);nn=N[aid,nm];assert si[0]<nn[0]<sched[aid,1][0] and nn[1][8]==nom
    ref,ids,Y=ss[1][1:];assert p['cids']==[ref,ids[nom],ids[4]] and p['conf']==recv(R[ids[nom]],R[ids[4]],Y[nom]-Y[4],cut);assert sel[nm]==p['final'] and p['final'] in (4,nom)
   cx=[]
   for t,ours,donor,other,delta in c['yoked']:
    ours0=R[ours];don=R[donor];yoke=R[other];ref=ss[t][1];assert ours==ss[t][2][5] and don[7]!=t and R[donor][4]==aid and don[8:10]==['option',5];assert yoke[8]=='fixed' and yoke[9]==(don[14] or [-1,-1]) and yoke[7]==t;assert delta==u(R[ref][11],ours0[11],g)-u(R[ref][11],yoke[11],g);cx.append([delta,int(ours0[14]!=don[14]),int(ours0[12]!=yoke[12]),ours0[14],don[14]])
   paths=[]
   for z in ss[2:]:
    ids=z[2];wrow=R[ids[5]];crow=R[ids[4]];paths.append(dict(wait= wrow[14],wait_steps=len(wrow[12]),wait_seen=len(wrow[15]),wait_div=recv(wrow,crow,z[3][5]-z[3][4],cut)[1],ends=[R[s][11] for s in ids],ref=R[z[1]][11],div=[recv(R[s],crow,z[3][a]-z[3][4],cut)[1] for a,s in enumerate(ids)]))
   cases.append(dict(src=src,ph=ph,w=ww,k=k,root=rt,h=h,cut=cut,nom=n,goal=g,frame=fr,typ=c['typ'],q=q,ix=c['indices'],weights=qq[1][12],joint=c['joint'],best=best,rank_ev=rank[q][0],span_ev=max(v[0] for v in rank.values())-min(v[0] for v in rank.values()),prior=c['prior'],score=pa['score'],nomination=pa['nom'],probe=pa['probe'],confirmation=pa['conf'],post=pa['post'],before=pa['before'],selection=sel,plan={n:p['nom'] for n,p in c['plans'].items()},pred={n:p['post'] for n,p in c['plans'].items()},first_pred={n:p['score'] for n,p in c['plans'].items()},paths=paths,yoked=cx,future=f))
  assert len(Q)==len(D['cases'])
 co=j(d/'cost.json')['counts']
 for nn in ['prefixes','prefix_steps','episodes','steps','references',*(['U/paired_credits','T/paired_credits','U/ordinary_credits','T/ordinary_credits','U/ordinary_steps','T/ordinary_steps','U/paired_steps','T/paired_steps'] if ph=='practice' else [])]:assert C[nn]==co[nn],(d,nn,C[nn],co[nn])
 return str(d),ph,C,whole,cases,adopt,co
def watch(d):return check_panel(Path(d))
def main():
 root=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();fin=j(root/'exit.json');assert fin['complete'];W=fin['waves'];cfg=j(root/'start.json')['cfg'];sources=cfg['sources'];ls=[d for i in sources for d in sorted((root/str(i)).iterdir()) if d.is_dir() and (d/'cost.json').is_file()];expected=len(sources)*(W+cfg['n_trial']+cfg['n_blind']);assert len(ls)==expected
 fields=['source','phase','panel','track','h','root','model','u','base_u','delta','goal_hit','base_goal_hit','intervened','steps','protected'];tot=defaultdict(Counter);contract_cost=defaultdict(Counter);n=0;mom=defaultdict(list);reviews=[];batch=defaultdict(Counter);rtsets=defaultdict(set);ordscore=defaultdict(Counter);examples=[]
 with ProcessPoolExecutor(max_workers=min(4,len(sources))) as pool,(out/'whole.csv').open('x',encoding='utf8',newline='') as fw,gzip.open(out/'cases.jsonl.gz','xt',encoding='utf8') as fc:
  cw=csv.writer(fw);cw.writerow(fields)
  for d,ph,c,rows,cases,ad,co in pool.map(watch,ls):
   n+=1;tot[ph].update(c);contract_cost[ph].update(co);cw.writerows(rows);reviews+=ad
   for r in rows:
    i,_,w,k,h,rt,nm,v,b,di=r[:10];rtsets[i,ph].add(rt)
    if ph=='practice' and nm in ('candidate','incumbent'):batch[i,k,w][nm]+=di;batch[i,k,w]['N']+=(nm=='candidate')
    elif ph=='trial' and nm!='native':ordscore[i,k][nm]+=di
   for ca in cases:
    rtsets[ca['src'],ph].add(ca['root']);fc.write(json.dumps(ca,separators=(',',':'))+'\n')
 for ph,z in contract_cost.items():assert z==Counter(fin['cost'][ph])
 for i in sources:
  assert not any(rtsets[i,a]&rtsets[i,b] for a,b in [('practice','trial'),('practice','blind'),('trial','blind')]);s=j(root/str(i)/'selection_before_blind.json')
  for k in 'UT':assert dict(ordscore[i,k])==s['trial'][k] and max(s['trial'][k],key=s['trial'][k].get)==s['selected'][k]
 for i,k,w,a in reviews:
  cum={n:sum(batch[i,k,u][n] for u in range(w-cfg['block']+1,w+1)) for n in ('candidate','incumbent','N')};dd=cum['candidate']-cum['incumbent'];assert dd==a['diff'] and cum['N']==a['n'] and (dd>0)==a['adopted'] and a['result']==(a['candidate'] if dd>0 else a['incumbent'])
 for stage in root.glob('*/last.json'):
  if stage.parent.name.isdigit():
   ss=j(stage);assert ss['w']==W and all(x==[cfg['warm_updates']+W*cfg['updates']]*2 for x in ss['steps'].values())
 vu=dict(complete=True,panels=n,source_count=len(sources),waves=W,raw=dict(tot),reviews=reviews,root_counts={str(z):len(v) for z,v in rtsets.items()},own_seconds=fin['online_seconds'],wall=fin['wall_seconds'])
 (out/'audit.json').write_text(json.dumps(vu,separators=(',',':')),encoding='utf8');print(n,'panels;',sum(t['episodes'] for t in tot.values()),'complete original episodes; re-read OK')
if __name__=='__main__':main()
