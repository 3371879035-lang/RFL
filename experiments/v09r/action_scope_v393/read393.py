"""Independent native readback; no simulation, revision of policies, or selection on held. Includes first attempts, practice cost and frozen time curves."""
from ground393 import *
from scopes393 import Program
from concurrent.futures import ProcessPoolExecutor
import argparse
def cc(z,**v):z.update({k:int(x) for k,x in v.items()})
def gz(p):return list(gziprows(p))
def outcome(bb,bt,g,ended):
 B0=np.array(bt);Y=yscore(bb,B0,g).astype(float);Y[B0<0]=np.nan
 for p,v in ended.items():Y[int(p)]=yscore(bb,v,g)
 return Y
def modes(d,ii,tag,ss,p0,u,selected,ph):
 n=len(p0);ar=np.arange(n);b=np.maximum(0,ss['base']);inc=np.maximum(0,ss['inc'])
 ret=dict(old=np.c_[p0,b[ar,p0]],base=np.c_[np.zeros(n,int),np.maximum(0,ss['nom'][:,0])],incoming=np.c_[u,inc[ar,u]])
 for label,key in [('current','current_whole'),('kept','kept_whole'),('fixed','current_fixed'),('earlyonly','current_earlyonly'),('freq','current_freq'),('utility','current_utility')]:ret[label]=d[tag+key]
 if ph=='blind':ret['selected']=ret[selected]
 return ret
def source(arg):
 r,i,c,last=arg;D=r/str(i);stages=['initial']+(['time_600','time_1200'] if last['seconds']>=1200 else [])+['frozen'];SS={s:js(D/(s+'.json')) for s in stages};sel=js(D/'chosen_before_blind.json');Q=defaultdict(Counter);P=defaultdict(Counter);C=defaultdict(Counter);O=defaultdict(Counter);Hh=defaultdict(Counter);R=defaultdict(Counter);S=defaultdict(Counter);ages=defaultdict(Counter);costs=defaultdict(Counter);res=Counter();credit=Counter();seen=defaultdict(set);fails=defaultdict(set);ex={};queries={};wholecheck=defaultdict(Counter)
 for ph,nw in [('practice',last['waves']),('trial',1),('blind',c['blind_panels'])]:
  for j in range(nw):
   loc=D/f'{j:03}_{ph}';zz=arr(loc/'before_prefix.npz');current=arr(loc/'current_path.npz');tst=arr(loc/'before_terminals.npz');q=js(loc/'questions.json');A=js(loc/'purchased.json');tasks=js(loc/'first_attempts.json');revision=js(loc/'feedback_revision.json');orig=js(loc/'result.json');pt=orig['part'];pr=ph=='practice';duo=pt not in ('discover','jury');co=orig['cost'];costs[pt].update(co)
   prefix={};native={};used=set()
   for row in gz(loc/'native.jsonl.gz'):
    typ,key=row[:2];ky=tuple(key)
    if typ=='prefix':o,ss,ee=row[2:];prefix[ky]=o,ss,ee
    else:
     b,tr,rc=row[2:];native[ky]=b,tr,rc
     assert 4<=len(tr)<=14 and all(t[2]==tr[ix][2] for ix,t in enumerate(rc))
     if ky[:-1] in prefix:
      o,sub,xe=prefix[ky[:-1]];assert o[:4]==[v[0]+[v[1]] for v in tr[:4]] and sub==[v[1] for v in rc[:4]] and xe==[v[2] for v in rc[:4]]
      if len(o)==5:assert tr[4][0]+[tr[4][1]]==o[-1] and rc[4][1]==(o[-1][9] if ky[-1]<0 else ky[-1])
   assert len(native)==co['physical_routes'] and sum(len(b[1]) for b in native.values())==co['physical_terminal_steps'] and sum(len(b[1]) for b in prefix.values())==co['physical_preview_steps']
   solo=defaultdict(list)
   for e in gz(loc/'one_path.jsonl.gz'):solo[tuple(e[0])].append(e[1:])
   for (k,h,a,root),recs in solo.items():
    assert [v[0] for v in recs] in (['first','response','observed'],['first','observed']);f=recs[0];en=recs[-1];_,bb,n0,trace,sub0,xe0=en;assert len(trace)==n0 and [ve[2] for ve in trace[:len(xe0)]]==xe0 and f[-1]==trace[3][0]+[trace[3][1]] and sub0[3]==(f[-1][9] if f[2]<0 else f[2])
    if len(recs)==3:
     rr=recs[1];assert rr[1:3]==[sub0[3],xe0[3]] and rr[3]==trace[4][0]+[trace[4][1]] and rr[5]==sub0[4] and abs(sum(rr[6])-1)<1e-5
   for k in K:
    t=k+'_';z={v[len(t):]:x for v,x in zz.items() if v.startswith(t)};ss={v[len(t):]:x for v,x in current.items() if v.startswith(t)};n=len(z['ids']);ii=np.arange(n);draw=z['draw'];p0=z['p0'];u=z['u'];actual={};service_ids=set()
    for h,v in enumerate(tasks[k]):
     if pr:
      ref=tuple(v['reference']);Bv=native[ref][0];used.add(ref);assert Bv==v['B'];root=v['root'];g=v['g'];uold=int(yscore(Bv,v['actual']['old']['bits'],g));service_ids.add(root)
      for a,run in v['actual'].items():
       records=solo[k,h,a,root];assert records[-1][1:3]==[run['bits'],run['steps']] and records[0][1]==run['p'] and run['a']==(records[1][5] if len(records)==3 else -1); yy=int(yscore(Bv,run['bits'],g));se=S[k+'/'+a];cc(se,n=1,steps=run['steps'],target_met=bool(run['bits']&g),safe=yy>0,lost=yy<0,net=yy,relative=yy-uold,help=yy>uold,hurt=yy<uold)
       if a!='old' and not run['bits']&g and run['a']>=0:fails[k+'/'+a].add(root)
     else:
      h=v['h'];a=v['arm'];v=v['actual'];rec=solo[k,h,a,v['root']];assert rec[-1][1:3]==[v['bits'],v['steps']];y0=A[k+'/'+a]['rows'][h];b0,ac=tst[t+a+'_current_whole'][h];assert b0==v['p'] and (v['a']==ac if ss['reach'][h,b0] else v['a']==-1);assert v['bits']==(y0['bt'][b0][ac] if ss['reach'][h,b0] else y0['ended'][str(b0)])
    assert not service_ids.intersection(set(z['ids']))
    for h in ii:
     for sl in ((0,1) if duo else (int(draw[h]),)):
      ky=tuple(z['ky'][h])+(z['ab'][h,sl],);ow,sb,ee=prefix[ky];assert ss['reach'][h,sl]==(len(ow)==5)
      if len(ow)==5:
       x=ss['xx'][h,sl];assert np.array_equal(x[:len(PRE_NAMES)],z['pre'][h,sl]) and np.array_equal(x[len(PRE_NAMES):len(PRE_NAMES)+len(LIVE_NAMES)],livefeatures(ow[3],ow[4],sb[3],ee[3]));assert np.array_equal(x[-8:-4].astype(bool),ss['menu'][h,sl]) and x[-4:].argmax()==ss['base'][h,sl] and bool(ss['menu'][h,sl,ss['base'][h,sl]])
    for a in METH:
     nm=k+'/'+a;t0=t+a+'_';stat=Q[pt+'/'+nm];order=q[nm]['plans'];v=A[nm];rows=v['rows'];buc=nm+'/'+pt;preview=n*(8 if duo else 4)
     if pr:credit[buc]+=c['credit393'][pt]-preview;assert credit[buc]==q[nm]['opening'] and co[nm+'/preview']==preview
     opts=modes(tst,ii,t0,ss,p0,u,sel[nm],ph);table=defaultdict(list);ys=[];hhs=[];assert len({rr['h'] for rr in rows})==len(rows)
     for k0,rr in enumerate(rows):
      cr=order[k0];h=cr['h'];command=cr['act'];assert rr['h']==h;id0=int(z['ids'][h]);assert id0==rr['root'] and rr['g']==z['g'][h];key=tuple(z['ky'][h]);ab=z['ab'][h];ref=key+(ab[0],-1);Bv=native[ref][0];assert Bv==rr['B'];reqs={ref};got=np.array(rr['bt']);end=rr['ended'];sl=draw[h];goal=rr['g']
      for p in ((0,1) if duo else (sl,)):
       pref=key+(ab[p],);ok=ss['reach'][h,p];assert pref in prefix
       if not ok:
        endkey=pref+(-1,);reqs.add(endkey);assert native[endkey][0]==end[str(p)] and np.all(got[p]<0);continue
       for ar0 in (range(4) if command<0 else {command,int(ss['base'][h,p])}):
        ke=pref+(-1 if ar0==ss['nom'][h,p] else ar0,);reqs.add(ke);bit,tr,rc=native[ke];assert got[p,ar0]==bit and rc[4][1]==ar0
       want={aa for aa in range(4) if got[p,aa]>=0};assert want==(set(range(4)) if command<0 else {command,int(ss['base'][h,p])})
      used.update(reqs);bill=sum(len(native[kk][1]) for kk in reqs);assert set(map(tuple,rr['keys']))==reqs and rr['bill']==bill
      if pr:
       ceiling=112 if duo else 70 if command<0 else 42;assert credit[buc]>=ceiling;credit[buc]-=bill
      yy=outcome(Bv,got,goal,end);ys.append(yy);hhs.append(h);cc(stat,purchased=1,routes=len(reqs),steps=bill);bb=int(ss['base'][h,sl])
      if pt in ('discover','jury','early','check'):seen[nm+'/'+pt].add(id0)
      if pt=='discover' and bb>=0:
       dd=yy[sl]-yy[sl,bb];cand=np.flatnonzero(~ss['menu'][h,sl]&np.isfinite(dd));means=tst[t0+'current_means'][h,sl];fp=tst[t0+'current_pred'][h,sl]
       for aa in cand:
        de=int(dd[aa]);va,vb=map(float,means[aa]);cc(stat,literal_tests=1,better=de>0,worse=de<0,unchanged=de==0,opposing=va*vb<0,head0_positive=va>0,head1_positive=vb>0,advises=fp[aa]>0,advises_help=fp[aa]>0 and de>0,advises_harm=fp[aa]>0 and de<0,advises_neutral=fp[aa]>0 and de==0)
        if (va>0)!=(vb>0):cc(stat,diff_hyp=1,diff_positive=de>0,diff_negative=de<0,diff_neutral=de==0,closer_freq=abs(de-va)<abs(de-vb),closer_utility=abs(de-vb)<abs(de-va));queries[nm,id0,int(aa)]=de
       if command>=0:assert command in cand and cr['theory']==means[command].tolist() and cr['leaf']==tst[t0+'current_leaves'][h,sl,command].tolist();r0=cr['remembered'];cc(stat,remembered=r0!=-1,chosen_not_random=not cr['explore']);assert r0==-1 or r0 in fails[nm]
      if pt in ('check','trial','blind'):
       for label,acts in opts.items():slot,ac=acts[h];table[label].append(int(yy[slot,ac]))
       if ph=='blind':
        fslot=int(p0[h]);incbase=ss['base'][h,fslot];eps=opts['fixed'][h,1];old=int(table['old'][-1]);fx=int(table['fixed'][-1]);delta=fx-old;eligible=bool(ss['reach'][h,fslot]);nov=eligible and not ss['menu'][h,fslot,eps];maxold=yy[fslot,ss['menu'][h,fslot]].max() if eligible else old;im=eligible and yy[fslot].max()>old;blk=im and maxold<=old
        for subkey,mask in [('all',eligible),('missed_menu',blk),('old_also_had_solution',im and not blk),('no_gain_available',eligible and not im)]:
         if mask:cc(O[nm+'/'+subkey],n=1,proposes_outside=nov,help=delta>0,hurt=delta<0,same=delta==0,net=delta)
        example=('missed_rescued' if blk and delta>0 else 'novel_harm' if nov and delta<0 else None)
        if example and nm+'/'+example not in ex:
         pg=Program(SS['frozen'][nm]['cur']);xp=ss['xx'][h,fslot];paths=[tt.route(xp) for tt in pg.T[eps]];ex[nm+'/'+example]=dict(source=i,panel=j,root=id0,goal=int(goal),base=int(Bv),slot=fslot,first_requests=list(map(int,ab)),old_request=int(incbase),new_request=int(eps),old_menu=np.flatnonzero(ss['menu'][h,fslot]).tolist(),bits=got[fslot].tolist(),pred=tst[t0+'current_means'][h,fslot,eps].tolist(),conditions=[[[BASIS[field],cut,side] for field,cut,side in path] for path in paths])
     if pr:
      assert credit[buc]==v['closing'] and credit[buc]>=0
      if len(rows)<len(order):assert credit[buc]<(112 if duo else 70 if order[len(rows)]['act']<0 else 42)
     T={key:np.array(vals,int) for key,vals in table.items()}
     if 'old' in T:
      for name,vv in T.items():assert int(vv.sum())==orig['scored'][nm][name]
      if pt=='check':
       pick=max(('kept','old','current'),key=lambda s:T[s].sum());assert pick==orig['scored'][nm]['take'];cc(wholecheck[nm],checks=1,accept=pick=='current',keep=pick=='kept',return_old=pick=='old',sum_changed=np.sum(T['current']!=T['kept']))
      if ph=='trial':assert sel[nm]==max(('old','kept','current'),key=lambda s:T[s].sum())
      if ph in ('trial','blind'):
       yc=T['old'];yy=np.stack(ys)
       for label,vv in T.items():
        dlt=vv-yc;slots,req=opts[label].T;cc(P[ph+'/'+nm+'/'+label],n=len(vv),net=vv.sum(),safe=(vv>0).sum(),lost=(vv<0).sum(),relative=dlt.sum(),help=(dlt>0).sum(),hurt=(dlt<0).sum(),early_switched=(slots!=p0).sum())
       if ph=='blind':
        for name,other in [('current','fixed'),('current','earlyonly'),('utility','freq')]:
         dlt=T[name]-T[other];cc(C[nm+'/'+name+'>'+other],n=n,net=dlt.sum(),help=(dlt>0).sum(),hurt=(dlt<0).sum())
        for tag in stages:
         pg=Program(SS[tag][nm]['cur']);slot=pg.first(z['px'],p0);ac=pg.predict(ss['xx'][ii,slot],np.maximum(0,ss['base'][ii,slot]),ss['menu'][ii,slot])['action'];val=yy[ii,slot,ac];dlt=val-yc;cc(ages[nm+'/'+tag],n=n,net=val.sum(),relative=dlt.sum(),help=(dlt>0).sum(),hurt=(dlt<0).sum())
         if tag=='frozen':assert np.array_equal(slot,opts['current'][:,0]) and np.array_equal(ac,opts['current'][:,1])
        actual[a]=T
     for row in revision.get(nm,[]):
      de=row['delta'];bef=row['before'];aft=row['after'];vv=R[nm];cc(vv,n=1,observed_help=de>0,observed_harm=de<0,observed_flat=de==0,new_positive=bef<=0<aft,new_nonpositive=bef>0>=aft,pos_dropped_after_harm=bef>0>=aft and de<0,pos_created_after_help=bef<=0<aft and de>0,closer=abs(aft-de)<abs(bef-de),further=abs(aft-de)>abs(bef-de),changed_selected=row['request']!=row['after_request']);vv['sq_before']+=(bef-de)**2;vv['sq_after']+=(aft-de)**2
    if ph=='blind':
     for a,b in [('inquire','uniform'),('inquire','practice'),('uniform','practice')]:
      for tag in ('current','selected','fixed'):
       delta=actual[a][tag]-actual[b][tag];cc(C[k+'/'+a+'>'+b+'/'+tag],n=len(delta),net=delta.sum(),help=(delta>0).sum(),hurt=(delta<0).sum())
   assert used==native.keys()
 for k in K:
  for a in METH:
   t=k+'/'+a+'/';d=[seen[t+pt] for pt in ('discover','jury','early','check')];assert sum(map(len,d))==len(set.union(*d))
 return dict(i=i,costs=costs,query=Q,policies=P,comparisons=C,opportunity=O,first_attempts=S,revisions=R,check=wholecheck,trajectory=ages,choices=Counter(k+'/'+v for k,v in sel.items()),examples=ex)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=H/('wire1' if w else 'run1');end=js(r/'exit.json');assert end['complete'];last=js(r/'train_end.json');c=js(r/'start.json')['cfg'];p=r/'readback';p.mkdir();keynames=('costs','query','policies','comparisons','opportunity','first_attempts','revisions','check','trajectory');out={k:defaultdict(Counter) for k in keynames};ch=Counter();ex={}
 with ProcessPoolExecutor(max_workers=min(len(c['sources']),6)) as pp:
  for v in pp.map(source,[(r,i,c,last) for i in c['sources']]):
   put(p/f"{v['i']}.json",v);ch.update(v['choices'])
   for key in keynames:
    for nm,q in v[key].items():out[key][nm].update(q)
   for nm,q in v['examples'].items():ex.setdefault(nm,q)
 for tag,z in out['costs'].items():assert z==end['cost'][tag]
 put(p/'summary.json',dict(**out,choices=ch,examples=ex))
if __name__=='__main__':main()
