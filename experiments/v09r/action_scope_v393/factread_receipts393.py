"""Rebuild signed choices and testable predictions from literal submissions and physical endpoints, without rerunning any task."""
from factrun393 import *
def C(z,**v):z.update({k:int(x) for k,x in v.items()})
def gz(p):return list(gziprows(p))
def pull(cols,k):return {s[len(k)+1:]:x for s,x in cols.items() if s.startswith(k+'_')}
def pair(z,x,y):
 d=x-y;C(z,n=len(d),better=(d>0).sum(),worse=(d<0).sum(),tie=(d==0).sum(),net=d.sum())
def source(arg):
 r,i,c,wire,rate=arg;o={s:defaultdict(Counter) for s in ('questions','forecasts','paired','opportunity','policies','event_brier','history_mixed','match','events_tested')};C0=Counter();ex={};rs=r/str(i);budget=Counter();probes=defaultdict(list);opt=dict.fromkeys(K,'old') if rate else js(rs/'selected_before_blind.json')
 for j,ph in (([(j,'practice') for j in range(2 if wire else 8)]+[(0,'trial')]) if not rate else [])+[(j,'blind') for j in range(1 if wire else 2)]:
  p=rs/f'{j:03}_{ph}';P=arr(p/'public_first.npz');terms={};pre={};used=set();pr=ph=='practice'
  for typ,key,*v in gz(p/'native.jsonl.gz'):
   key=tuple(key)
   if typ=='prefix':pre[key]=v
   else:
    b,tr,rc=v;terms[key]=(b,len(tr));assert len(rc)==min(5,len(tr)) and [a[2] for a in rc]==[a[2] for a in tr[:len(rc)]] and 4<=len(tr)<=14
    if key[:-1] in pre:
     obs,sb,xe=pre[key[:-1]];assert obs[:4]==[a[0]+[a[1]] for a in tr[:4]] and sb==[a[1] for a in rc[:4]] and xe==[a[2] for a in rc[:4]]
     if len(obs)==5:assert rc[4][1]==(key[-1] if key[-1]>=0 else obs[4][9]) and obs[4]==tr[4][0]+[tr[4][1]]
  C(C0,physical_routes=len(terms),physical_steps=sum(v[1] for v in terms.values()),preview_steps=sum(len(v[1]) for v in pre.values()))
  def check(row,z,ss,requests,limited):
   h=row['h'];rt=row['root'];assert rt==z['ids'][h] and row['g']==z['g'][h];ky=tuple(z['ky'][h]);ab=z['ab'][h];ref=ky+(ab[0],-1);assert terms[ref][0]==row['B'];keys={ref};bits=np.array(row['bt'])
   for pp,aa in requests.items():
    pk=ky+(ab[pp],);obs,subm,xe=pre[pk];assert np.array_equal(past(obs,subm,xe),z['past'][h]);assert ss['reach'][h,pp]==(len(obs)==5)
    if len(obs)==4:
     kk=pk+(-1,);assert row['ended'][str(pp)]==terms[kk][0] and (bits[pp]<0).all();keys.add(kk);continue
    assert set(np.where(bits[pp]>=0)[0])==set(aa)
    for a in aa:
     kk=pk+(-1 if a==ss['nom'][h,pp] else a,);keys.add(kk);assert terms[kk][0]==bits[pp,a]
   assert keys==set(map(tuple,row['keys'])) and row['nr']==len(keys) and row['bill']==sum(terms[kk][1] for kk in keys);used.update(keys)
  if pr:
   S0=arr(p/'before_test.npz');qu=js(p/'proposed_experiments.json');bought=js(p/'bought.json');post=js(p/'after_evidence.json')
   for k in K:
    z=pull(P,k);ss=pull(S0,k);e=ss['e'];dd=ss['delta'];b=ss['base'];m=ss['menu'];g=z['g'];n=len(g);first=z['draw']; seed=c['seed']+i*1231+j*2039+int(k=='T')*59
    for arm in ('before','active','uniform'):
     nm=k+'/'+arm;assert qu[nm]==cards(e,dd,ss[arm+'_estimate'],m,seed,'active' if arm=='before' else arm)
    for arm in ('active','uniform'):
     nm=k+'/'+arm;st=o['questions'][nm];rows=bought[nm]['rows'];oldlist=qu[k+'/before'];issued=qu[nm];budget[nm]+=1400-4*n;assert budget[nm]==bought[nm]['opening'];C(st,previews=4*n,waves=1,in_panel_changed=post[nm]['same_panel_changed'])
     if arm=='active' and j>0 and len(rows):
      t=len(rows);tag=lambda v:(v['h'],v['a'],v['event']);ref=[tag(v) for v in oldlist[:t]];now=[tag(v) for v in issued[:t]];C(st,followup_waves=1,first_changed=ref[0]!=now[0],ordered_changed=sum(a!=b for a,b in zip(ref,now)),paid_cards=len(now),new_to_paid=len(set(now)-set(ref)))
     for q,v in zip(issued,rows):
      h,a,ev,L,R=[q[x] for x in ('h','a','event','low','high')];pp=first[h];base=b[h];assert budget[nm]>=42 and not m[h,a] and (q['prob']==e[h,a,[L,R],ev].tolist()) and q['net']==dd[h,a].tolist();check(v,z,ss,{pp:{base,a}},True);budget[nm]-=v['bill'];zo=v['bt'][pp][base];za=v['bt'][pp][a];actual,delta=events(v['B'],zo,za,g[h]);is1=int(actual[ev]);x,y=q['prob'];C(st,tests=1,charged=v['bill'],helps=delta>0,hurts=delta<0,neutral=delta==0,high_better=(y-is1)**2<(x-is1)**2,low_better=(y-is1)**2>(x-is1)**2,tied=(y-is1)**2==(x-is1)**2);es=o['events_tested'][nm+'/'+EVENTS[ev]];C(es,n=1,observed=is1);es['brier_low']+=(x-is1)**2;es['brier_high']+=(y-is1)**2
      probes[nm].append((int(z['ids'][h]),int(a),int(za),int(zo),int(base)))
      if y>x+.1 and k+'/'+arm+('/occurred' if is1 else '/absent') not in ex:
       ex[k+'/'+arm+('/occurred' if is1 else '/absent')]=dict(source=i,root=v['root'],wave=j,g=v['g'],old=int(base),new=a,B=v['B'],terminals=[zo,za],event=EVENTS[ev],low=HEAD[L],high=HEAD[R],p=q['prob'],observed=is1,relative=int(delta))
     assert budget[nm]==bought[nm]['closing'] and (len(rows)==len(issued) or budget[nm]<42)
  else:
   S0=arr(p/'committed_responses.npz');early=arr(p/'committed_first.npz');rows=js(p/'actual.json');stated=js(p/'outcome.json');firsts=js(p/'first_attempts.json');solo=defaultdict(list)
   for tid,typ,*u in gz(p/'uninterrupted.jsonl.gz'):solo[tuple(tid)].append([typ,*u])
   for k in K:
    z=pull(P,k);ss=pull(S0,k);ee=pull(early,k);rr=rows[k];n=len(rr);ii=np.arange(n);p0=z['p0'];base=ss['base'][ii,p0];m=ss['menu'][ii,p0];ok=ss['reach'][ii,p0];g=z['g'];Y=np.stack([outcomes(q) for q in rr]);Bits=np.stack([q['bt'] for q in rr]);way={nm[5:]:v for nm,v in ss.items() if nm.startswith('plan_')}
    for v in rr:check(v,z,ss,{0:range(4),1:range(4)},False)
    for f in firsts[k]:
     h=f['h'];r0=solo[k,h,f['actor'],f['root']];assert r0[0][0]=='first' and r0[-1][0]=='end' and len(r0) in (2,3);pp,aa=way[f['actor']][h];assert f['p']==pp==r0[0][1] and (aa==f['cmd']==r0[1][5] if ok[h] and pp==p0[h] else (f['cmd']==aa if ss['reach'][h,pp] else f['cmd']==-1));assert f['bits']==r0[-1][1]==(rr[h]['bt'][pp][aa] if ss['reach'][h,pp] else rr[h]['ended'][str(pp)]);tr=r0[-1][3];sb=r0[-1][4];xe=r0[-1][5];assert len(tr)==f['steps'] and xe==[v[2] for v in tr[:len(xe)]] and sb[3]==(tr[3][1] if r0[0][2]<0 else r0[0][2])
     if ss['reach'][h,pp]:assert r0[1][0]=='late' and sb[4]==aa and r0[1][1:3]==[sb[3],xe[3]] and r0[1][3]==tr[4][0]+[tr[4][1]]
     C(C0,services=1,service_steps=f['steps'])
    vals={nm:Y[ii,x[:,0],x[:,1]].astype(int) for nm,x in way.items()};old=vals['old']
    if ph=='trial':assert opt[k]==max(('old',)+TAGS,key=lambda t:vals[t].sum())
    if ph=='blind':assert np.array_equal(way['selected'],way[opt[k]])
    for nm,y in vals.items():
     if nm in ee:assert np.array_equal(way[nm][:,0],ee[nm])
     if nm.endswith('_fixed'):assert np.array_equal(way[nm][:,0],p0)
     d=y-old;truth=dict(n=n,net=int(y.sum()),safe=int((y>0).sum()),lost=int((y<0).sum()),help=int((d>0).sum()),hurt=int((d<0).sum()),relative=int(d.sum()));assert truth==stated[k][nm];o['policies'][ph+'/'+k+'/'+nm].update(truth)
    if ph!='blind':continue
    m0=np.where(m,Y[ii,p0],-np.inf).max(1);chance=ok&(Y[ii,p0].max(1)>old)&(m0<=old);no_gain=ok&(Y[ii,p0].max(1)<=old)
    for nm,x in way.items():
     if not nm.endswith('_fixed'):continue
     a=x[:,1];d=vals[nm]-old
     for lab,mask in [('missed_menu',chance),('no_improvement_available',no_gain),('all_reached',ok)]:
      v=o['opportunity'][k+'/'+nm+'/'+lab];C(v,n=mask.sum(),outside=(mask&~m[ii,a]).sum(),help=(mask&(d>0)).sum(),hurt=(mask&(d<0)).sum(),net=d[mask].sum())
    comps=[('remember_active','before'),('remember_uniform','before'),('replay_active','archive_more'),('replay_uniform','replay_active'),('replay_active','remember_active'),('replay_uniform','remember_uniform')]+([('replay_uniform','uniform_archive_matched'),('archive_more','archive_highrate')] if rate else [('remember_marginal','present_marginal'),('remember_paired','present_paired'),('present_paired','present_marginal'),('remember_paired','remember_marginal')])
    for a,b0 in comps:
     for suffix in ('','_fixed'):
      lhs,rhs=a+suffix,b0+suffix;st=o['paired'][k+'/'+lhs+' vs '+rhs];pair(st,vals[lhs],vals[rhs]);C(st,changed_plan=np.any(way[lhs]!=way[rhs],axis=1).sum())
      if a=='replay_active' and b0=='archive_more' and suffix=='_fixed':
       diff=vals[lhs]-vals[rhs]
       for slug,mark in [('helped',diff>0),('harmed',diff<0)]:
        lab=k+'/fresh_vs_archive/'+slug
        if lab not in ex and np.any(mark):
         h=int(np.where(mark)[0][0]);aa=int(way[lhs][h,1]);bb=int(way[rhs][h,1]);ex[lab]=dict(source=i,panel=j,root=rr[h]['root'],base=int(base[h]),reference=int(rr[h]['B']),g=int(g[h]),old_menu=np.where(m[h])[0].tolist(),archive_request=bb,fresh_request=aa,outcomes=rr[h]['bt'][p0[h]],archive_value=int(vals[rhs][h]),fresh_value=int(vals[lhs][h]))
    rridx,aa=np.where(ok[:,None]&~m);pidx=p0[rridx];Bv=np.array([q['B'] for q in rr]);truth,dd=events(Bv[rridx],Bits[rridx,pidx,base[rridx]],Bits[rridx,pidx,aa],g[rridx])
    for nm in ('before','archive_more','replay_active','replay_uniform'):
     pred=ss[nm+'_e'][rridx,pidx,aa];D=ss[nm+'_d'][rridx,pidx,aa];assert (pred>=-1e-5).all() and (pred<=1.00001).all()
     for h,name in enumerate(HEAD):
      sq=(pred[:,h].astype(float)-truth)**2;st=o['forecasts'][k+'/'+nm+'/'+name];C(st,n=len(rridx),actual_nonzero=(dd!=0).sum());st['sq_all']+=float(sq.sum());err=D[:,h]-dd;st['sq_delta']+=float((err**2).sum())
      if nm=='before':
       for ev,ename in enumerate(EVENTS):
        st=o['event_brier'][k+'/'+name+'/'+ename];C(st,n=len(rridx),positive=truth[:,ev].sum());st['sq']+=float(sq[:,ev].sum())
  assert used==set(terms)
 if not rate:
  for nm,test in probes.items():
   k,arm=nm.split('/');q=pull(arr(rs/(k+'_personal_comparisons.npz')),arm);assert q['ids'].tolist()==[v[0] for v in test] and q['probe'].tolist()==[v[1] for v in test];ix=np.arange(len(test));assert q['bits'][ix,q['probe']].tolist()==[v[2] for v in test] and q['bits'][ix,q['base']].tolist()==[v[3] for v in test] and np.array_equal(q['fold'],hashcode(q['ids'],393719)%5);assert len(set(q['ids']))==len(test);C(o['questions'][nm],grad=(q['fold']<3).sum(),cal=(q['fold']>=3).sum())
 fit=js(rs/'fit.json')
 for nm,f in fit.items():o['match'][nm].update(f['matched'])
 return dict(**o,physical=C0,examples=ex,source=i)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');ap.add_argument('--rate',action='store_true');v=ap.parse_args();r=H/(('rate' if v.rate else 'fact')+('_wire1' if v.wire else '1'));assert js(r/'exit.json')['complete'];q=js(r/'start.json')['cfg'];p=r/'readback_facts2';p.mkdir();out=defaultdict(lambda:defaultdict(Counter));tot=Counter();ex={}
 with ProcessPoolExecutor(max_workers=min(4,len(q['sources']))) as pp:
  for row in pp.map(source,[(r,i,q,v.wire,v.rate) for i in q['sources']]):
   put(p/(str(row['source'])+'.json'),row);tot.update(row['physical'])
   for k,vv in row.items():
    if k in ('examples','physical','source'):continue
    for key,x in vv.items():out[k][key].update(x)
   for key,x in row['examples'].items():ex.setdefault(key,x)
 put(p/'summary.json',dict(**out,physical=tot,examples=ex))
if __name__=='__main__':main()
