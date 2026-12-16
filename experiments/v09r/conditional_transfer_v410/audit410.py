"""Read only native captures. Verify frozen decisions, disjoint trials and physically realized returns."""
from infra410 import *
from reader410 import Head,Decision,ROLES,sym
from learner407 import design
from audit407 import nsteps,reconstruct,uc
from rotation409 import payoff
from itertools import permutations
from collections import defaultdict
MARK={'issue_B','slate','ask410','teach_on_other_tapes','plans410','nom410','lock410'}
RXS=ROLES+('cross_count_once','self_count_once')
PAIRS=[('cross',b) for b in ('self','common','sham','mask','direct3','old_cross','old_self','old_direct3','archive_cross')]+[('archive_cross','archive_self'),('self','old_self'),('direct3','old_direct3'),('self','mask'),('mask','direct3'),('old_cross','old_self'),('cross_count_once','self_count_once'),('cross_count_once','direct3'),('cross_count_once','cross')]
def unique_credit(U):
 n=len(U);cnt=n*(n-1)*(n-2)
 # Independent computation, not using the training target implementation.
 return sum((U[i]+U[j]>0)*U[k] for i,j,k in permutations(range(n),3))/cnt
def natives(dp):
 raw={};mk={};cc=Counter()
 with gzip.open(dp/'native.jsonl.gz','rb') as fp:
  for ix,line in enumerate(fp):
   v=json.loads(line);kind=v[2];key=(v[0],v[3])
   if kind in ('ref','edit','episode'):
    assert key not in raw;raw[key]=(v,ix);cc.update(episodes=1,steps=nsteps(v),refs=int(kind=='ref'),conditional_edits=int(kind=='edit'))
   elif kind in MARK:
    key+=(kind,);assert key not in mk;mk[key]=(v,ix)
 assert cc==Counter(read(dp/'usage.json')['native']);return raw,mk,cc
def trip(raw,k,r,t,tape,lo,hi,stage):
 bb,ref=t['ids'][:2];b,bi=raw[k,bb];rf,ri=raw[k,ref];h,g=r['h'],r['g']
 assert lo<min(bi,ri)<=max(bi,ri)<hi and b[1]==rf[1]==stage and b[4:6]==rf[4:6]==[h,tape]
 yy={};steps={}
 for name,sid in t['ids'][2].items():
  a=int(name);e,index=raw[k,sid];assert lo<index<hi and e[1]==stage
  yy[a]=reconstruct(b,rf,e,r['opts'][a],g);steps[a]=nsteps(b)+nsteps(rf)+nsteps(e)
 assert t['y']=={str(a):v for a,v in yy.items()} and t['base']==[int(bool(b[8]&g)),uc(b[8],rf[6][7],g)]
 return yy,steps
def add_pair(c,d,rot,nomad,keepad,nv):
 c.update(n=1,d=d,w=int(d>0),l=int(d<0),t=int(d==0),r=rot,rw=int(rot>1e-12),rl=int(rot< -1e-12),action=int(nomad),keep_diff=int(keepad),nom_better=int(nv>0),nom_worse=int(nv<0),nom_tied_if_changed=int(nomad and nv==0))
def audit(args):
 i,out,ph,wire=args;isblind=ph=='blind';mdir=HERE/('fit_wire1' if wire else 'fit1')/'models'/str(i);trainpack=HERE/('new_wire1' if wire else 'new1')/'models'/str(i)
 md=out/'models'/str(i);md.mkdir(exist_ok=True)
 prev={k:previous(i,k) for k in 'UT'};pos=Counter();seen=set();agg=defaultdict(Counter);pairs=defaultdict(Counter);split=defaultdict(Counter);strata=defaultdict(Counter);examples={};source=Counter();nats=Counter();measure=Counter()
 hds={};pack={}
 for k in 'UT':
  if isblind:hds[k]=[Head(mdir/(k+'_'+tag+'.npz')) for tag in ('full','archive')];assert [sha(mdir/(k+'_'+a+'.npz')) for a in ('full','archive')]==read(md/'frozen.json')[k]
  else:
   with np.load(trainpack/(k+'.npz'),allow_pickle=False) as f:pack[k]={key:f[key] for key in ('ids','x','oc','y')}
 for w,dp in enumerate(sorted((out/'capture'/str(i)).glob('*_'+ph))):
  raw,mk,cc=natives(dp);nats.update(cc)
  for k in 'UT':
   bank,res=prev[k]
   for r in read(dp/(k+'_cases.json')):
    h,g,rt=r['h'],r['g'],r['rt'];assert (k,rt) not in seen;seen.add((k,rt))
    lo=(116141000000 if wire else 111141000000)+(1000000000 if isblind else 0)
    assert lo<=rt<lo+100000000; b,bo=raw[k,r['first'][0]];rf,ri=raw[k,r['first'][1]]
    assert b[4:6]==rf[4:6]==[h,-1] and mk[k,h,'issue_B'][1]<min(bo,ri) and r['failed']==(not bool(b[8]&g))
    yes='opts' in r;source.update(ordinary=1,fail=int(r['failed']),eligible=int(yes))
    if not yes:
     assert (k,h,'slate') not in mk and (k,h,'plans410') not in mk and (k,h,'ask410') not in mk;continue
    opt=r['opts'];sl,si=mk[k,h,'slate'];assert sl[4]==opt and max(bo,ri)<si and len(set(map(tuple,opt)))==6
    x=design(b[9],g,opt);s=bank.from_public(b[9],g,opt);q=query(s,res)
    if not isblind:
     pl,pi=mk[k,h,'ask410'];te,ti=mk[k,h,'teach_on_other_tapes'];assert si<pi<ti and r['q']==pl[4]==q and te[4]==list(range(6))
     obs,_=trip(raw,k,r,r['obs'],0,pi,ti,'first_probe');assert set(obs)=={q}
     got=[]
     for jj,t in enumerate(r['tapes']):
      yy,_=trip(raw,k,r,t,jj+1,ti,10**15,'practice_alternatives');assert set(yy)==set(range(6));got.append([yy[a][1] for a in range(6)])
     target=unique_credit(np.array(got));n=pos[k];pos[k]+=1;D=pack[k]
     assert D['ids'][n]==rt and np.array_equal(D['x'][n],x) and np.count_nonzero(D['oc'][n]>=0)==1 and D['oc'][n,0,q]==sym(obs[q])
     np.testing.assert_allclose(target,D['y'][n,0],atol=1e-14,rtol=0);continue
    dec=Decision(s,x,q,*hds[k]);pl,pi=mk[k,h,'plans410'];nm,ni=mk[k,h,'nom410'];lk,li=mk[k,h,'lock410']
    assert si<pi<ni<li and dec.qs==r['q']==pl[4] and {z:v.tolist() for z,v in dec.noms.items()}==pl[5] and [dec.foil,dec.donor]==pl[6:]==[r['foil'],r['donor']]
    for hd in hds[k]:assert rt not in hd.memory_root
    obs,c0=trip(raw,k,r,r['obs'],0,pi,ni,'real_probe');one,c1=trip(raw,k,r,r['one'],1,ni,li,'whole_one');two,c2=trip(raw,k,r,r['two'],2,ni,li,'whole_two')
    a=dec.nominations(obs);assert a==r['nom']==nm[4] and set(obs)==set(dec.qs.values()) and set(one)==set(two)==set(a.values())
    keep={role:act if one[act][1]+two[act][1]+(obs[act][1] if role in ('direct3','old_direct3') else 0)>0 else -1 for role,act in a.items()}
    assert keep==r['keep']==lk[4];held=[]
    for jj,t in enumerate(r['future'],3):
     yy,_=trip(raw,k,r,t,jj,li,10**15,'fresh_visits');assert set(yy)==set(range(6));held.append([yy[j] for j in range(6)])
    A=np.asarray(held);assert A.shape==(8,6,3);U=A[:,:,1];G=A[:,:,2];Y=U.mean(0);gg=G.mean(0);ybar=unique_credit(U);val=payoff(U,G);ii=np.arange(8)
    def vpick(aa):return float(Y[aa]) if aa>=0 else 0.
    for role in ('cross','self'):
     aa=a[role];key=role+'_count_once';a[key]=aa;keep[key]=aa if one[aa][1]+two[aa][1]+(obs[q][1] if q==aa else 0)>0 else -1
    u={z:vpick(keep[z]) for z in RXS};nval={z:float(Y[a[z]]) for z in RXS};rot={};rg={};nomrot={};rfirst={}
    o=obs[q];sym0=sym(o);oc=(A[:,:,0]*5+A[:,:,1]+2)*3+A[:,:,2]+1
    gbase=np.mean([t['base'][0] for t in r['future']]);remaining=np.arange(6)!=q
    for role in RXS:
     base=role.replace('_count_once','');qq=dec.qs[base];act=a[role];sel=keep[role]
     nn=dec.noms[base][oc[:,qq]];off=np.full(8,3 if base in ('direct3','old_direct3') else 0)
     if role.endswith('_count_once'):off=3*(nn==qq).astype(int)
     per=val[ii,off,nn];rot[role]=float(per.mean());rfirst[role]=per;rg[role]=float(val[ii,off+1,nn].mean());nomrot[role]=nn
     m=agg[role];m.update(n=1,u=u[role],rot=rot[role],goal=gbase+(gg[sel] if sel>=0 else 0.),kept=int(sel>=0),help=int(u[role]>0),harm=int(u[role]<0),flat=int(sel>=0 and u[role]==0),right_nom=int(nval[role]>0),negative_nom=int(nval[role]<0),q_equals_a=int(qq==act),steps=c0[qq]+c1[act]+c2[act])
     if role in dec.scores:
      pred=dec.scores[role][sym0];err=pred[remaining]-ybar[remaining];m.update(mse=float(np.mean(err**2)),bias=float(err.mean()))
    for l,rr in PAIRS:
     d=u[l]-u[rr];r0=rot[l]-rot[rr];nv=nval[l]-nval[rr];key=l+'-'+rr
     add_pair(pairs[key],d,r0,a[l]!=a[rr],keep[l]!=keep[rr],nv)
     if (l,rr)==('cross','self'):
      split[str(int(w>=8))].update(n=1,d=d,r=r0)
      for sub in [('actual_local_only' if o==[3,0,0] else 'actual_other'),('sham_receipt_same' if dec.foil==sym0 else 'sham_receipt_different')]:
       add_pair(strata[sub],d,r0,a[l]!=a[rr],keep[l]!=keep[rr],nv)
      for ix in range(8):
       tag='rot_local_only' if A[ix,q].tolist()==[3,0,0] else 'rot_other'
       ac=nomrot[l][ix]!=nomrot[rr][ix];dg=rfirst[l][ix]-rfirst[rr][ix]
       strata[tag].update(n=1,action=int(ac),r=float(dg),rw=int(dg>1e-12),rl=int(dg< -1e-12))
      if d!=0:
       label='help' if d>0 else 'harm'
       if label not in examples:
        examples[label]=dict(i=i,track=k,rt=rt,q=q,probe=opt[q],receipt=o,full=a[l],full_action=opt[a[l]],self=a[rr],self_action=opt[a[rr]],prior_scores=dec.v.tolist(),full_scores=dec.scores[l][sym0].tolist(),self_scores=dec.scores[rr][sym0].tolist(),full_trials=[one[a[l]][1],two[a[l]][1]],self_trials=[one[a[rr]][1],two[a[rr]][1]],final=[u[l],u[rr]],full_nom_value=nval[l],self_nom_value=nval[rr])
    base=dec.v[remaining];inc=dec.scores['cross'][sym0,remaining]-base;resid=ybar[remaining]-base
    measure.update(n=1,opportunities=int(Y.max()>0),allflat=int(not U.any()),alignment=float(np.mean(2*inc*resid)),energy=float(np.mean(inc**2)),true_sham_diff=int(sym0!=dec.foil),positive_nom_unchanged=0)
    if a['cross']!=a['self']:
     where='to_probe' if a['cross']==q else 'from_probe' if a['self']==q else 'between_untried'
     add_pair(strata[where],u['cross']-u['self'],rot['cross']-rot['self'],True,keep['cross']!=keep['self'],nval['cross']-nval['self'])
 if not isblind:
  for k,d in pack.items():assert pos[k]==len(d['ids'])
 z=next(a for a in read(out/'exit.json')['workers'] if a['i']==i);assert Counter(z['n'])==source and Counter(z['cost'])==nats
 return dict(i=i,counts=source,cost=nats,metrics=agg,pairs=pairs,stats=measure,strata=strata,examples=examples,wave_halves=split)
def main():
 mode,ph,name=sys.argv[1:4];ids=modes(mode);out=HERE/name;assert read(out/'exit.json')['complete'] and read(out/'start.json')['mode']==mode
 with ProcessPoolExecutor(min(8,len(ids))) as pool:rr=list(pool.map(audit,[(i,out,ph,mode=='wire') for i in ids]))
 dump(out/'audited.json',dict(role='stored-reconstruction; no new simulation',sources=rr,sha=sha(Path(__file__))));print([(v['i'],v['counts']) for v in rr],flush=True)
if __name__=='__main__':main()

