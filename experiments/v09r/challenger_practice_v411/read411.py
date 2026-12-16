"""Read-only blind score: reconstruct four empirical paths (base/reference/edits/retention)
from native traces. One held root counts once. Every tested variant faces the same noise."""
from audit_native411 import *
from run411v2 import LIVE_ROLES,legacy_model
from policy411 import weights,MATCH,propose,gate408
from commit411 import promised
from collections import defaultdict
def nums(yy):return np.array([yy[j] for j in range(6)],int)
def pay(y,k):return float(y[k]) if k>=0 else 0.
def live(arg):
 i,out,wire=arg;man=read(out/'start.json');wts=weights(P/man['train']/'freeze.npz');assert man['frozen']==sha(P/man['train']/'freeze.npz')
 md={k:source(i,k) for k in 'UT'};prev={k:ev.oldmodel(i,k) for k in 'UT'};m408={k:legacy_model(i,k) for k in 'UT'}
 seen=set();root=Counter();cost=Counter();M=defaultdict(Counter);pairs=defaultdict(Counter);mech=Counter();examples={};mix=defaultdict(Counter)
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  raw,marks,nat=native(dp);cost.update(nat);cards=read(dp/'cards.json')
  for k in 'UT':
   op=prev[k];oldW=op.prepare(cards[k])
   for r in read(dp/(k+'_cases.json')):
    bb,z=original(k,r,raw,marks);rt=r['rt'];key=k,rt;assert key not in seen;seen.add(key)
    lo=(137141100000 if wire else 132141100000);assert lo<=rt<lo+100000000
    root.update(ordinary=1,fail=int(r['failed']),eligible=int(bool(z)))
    if not z:continue
    ct=Context(bb[9],r['g'],r['opts'],*md[k]);q=ct.q;d=ct.direct
    assert rt not in ct.sc.ids and rt not in md[k][2].memory_root
    leg=op.begin_failure(oldW,bb[9],r['g'],r['opts'][:4]);qs={n:q for n in LIVE_ROLES};qs.update(legacy408=leg.q,direct3=d)
    perm=r['perm'];assert sorted(perm)==list(range(6)) and z['q'][4:]==[qs,perm] and r['q']==qs and set(z['first'])==set(qs.values())
    o=z['first'][q];s,c=ct.first(o);adv,ps,pp=promised(ct,o,md[k][0].p,md[k][4],wts['full'])
    nom={n:s for n in MATCH+('advance',)};nom.update(direct3=d,old_cross=c,legacy408=leg.after_diagnostic(z['first'][leg.q]))
    assert z['s'][4:6]==[nom,adv] and r['advance']==adv and r['s']==nom and r['c']==c and set(z['second'])==set(nom.values())
    np.testing.assert_allclose(z['s'][6],ps,rtol=1e-8,atol=1e-11);np.testing.assert_allclose(z['s'][7],pp,atol=1e-12)
    v=z['second'][s];case=Question(ct,o,v);last=propose(case,wts,o,v,perm);last.update(advance=adv,direct3=d,old_cross=c,legacy408=leg.after_first_whole(z['second'][leg.a]))
    b=last['full'];assert r['b']==last==z['b'][4] and set(z['third'])==set(last.values())
    np.testing.assert_allclose(z['b'][5],case.score(wts['full'],'full'),rtol=1e-9,atol=1e-11)
    fc=case.promise(b);assert fc==r['forecast']==z['b'][6]
    kept={n:independent_keep(qs[n],z['first'][qs[n]][1],nom[n],z['second'][nom[n]][1],j,z['third'][j][1]) for n,j in last.items() if n!='legacy408'};kept['legacy408']=gate408(leg,z['third'][leg.b],m408[k])
    assert kept==r['keep']==z['lock'][4];post=case.post(b,z['third'][b]);np.testing.assert_allclose(r['post'],post);np.testing.assert_allclose(z['lock'][5],post)
    fs=[nums(trip(raw,k,r,t,j,z['lt'],10**15,'fresh_visits')[0]) for j,t in enumerate(r['future'],3)]
    A=np.array(fs);assert A.shape==(8,6,3);U=A[:,:,1];G=A[:,:,2];Y=U.mean(0);gg=G.mean(0);gb=np.mean([t['base'][0] for t in r['future']])
    missed=bool(Y.max()>0 and Y[c]<=0 and Y[s]<=0);oppor=bool(Y.max()>0)
    mech.update(n=1,opportunity=int(oppor),missed=int(missed),all_flat=int(not U.any()),baseline_goal=gb,decision_changed_by_receipt=int(b!=adv))
    new=b not in (q,s,c)
    if b!=s:
     lbl=(U[:,b]>U[:,s]).astype(float);p0=fc['p_b_beats_s'];p1=post[1];two=all(x is not None for x in fc['groups']);mech.update(challenged=1,brier_before=np.mean((lbl-p0)**2),brier_after=np.mean((lbl-p1)**2),posterior_shift=int(abs(p1-p0)>1e-12),two_groups=int(two),different_mode=int(two and fc['groups'][0]['mode']!=fc['groups'][1]['mode']),forecast_mass_gain=abs(p1-p0))
    uu={n:pay(Y,j) for n,j in kept.items()}
    for n,j in last.items():
     m=M[n];v0=uu[n];a=nom[n];sel=kept[n];fresh=j not in (q,s,c);m.update(n=1,u=v0,goal=gb+pay(gg,sel),kept=int(sel>=0),good=int(v0>0),harm=int(v0<0),flat_kept=int(sel>=0 and v0==0),nominated_good=int(max(Y[a],Y[j])>0),seen_good=int(max(Y[qs[n]],Y[a],Y[j])>0),last_good=int(Y[j]>0),different=int(j!=a),outside_old=int(fresh),positive_outside_old=int(fresh and Y[j]>0),steps=sum(z['cost'][t][act] for t,act in enumerate((qs[n],a,j))))
     if missed:m.update(miss_n=1,miss_found=int(max(Y[a],Y[j])>0),miss_last_good=int(Y[j]>0),miss_kept=int(v0>0),miss_new_found=int(fresh and Y[j]>0),miss_revisit_found=int(j==q and Y[j]>0),miss_new_kept=int(fresh and sel==j and v0>0),miss_revisit_kept=int(j==q and sel==q and v0>0))
    for n in LIVE_ROLES:
     if n=='full':continue
     p=pairs[n];v0=uu['full'];v1=uu[n];du=v0-v1
     p.update(n=1,d=du,win=int(du>0),lose=int(du<0),tie=int(du==0),action_diff=int(b!=last[n]),keep_diff=int(kept['full']!=kept[n]),new_good=int(v0>0 and v1<=0),lost_good=int(v0<=0 and v1>0),new_harm=int(v0<0 and v1>=0),avoided_harm=int(v0>=0 and v1<0))
    split=str((k,int(dp.name.split('_')[0])//12));mix[split].update(n=1,u=uu['full'],vs_repeat=uu['full']-uu['repeat'],vs_plain=uu['full']-uu['plain'],vs_yoked=uu['full']-uu['yoked'],vs_advance=uu['full']-uu['advance'])
    dd=uu['full']-uu['repeat'];labels=[]
    if abs(dd)>0:labels.append('improve' if dd>0 else 'hurt')
    if missed and uu['full']>0 and new:labels.append('saved_outside_old')
    if b!=adv and uu['full']!=uu['advance']:labels.append('second_help' if uu['full']>uu['advance'] else 'second_hurt')
    for tag in labels:
     if tag in examples:continue
     examples[tag]=dict(i=i,track=k,root=rt,q=q,s=s,c=c,b=b,ahead=adv,opts=r['opts'],first=o,second=v,third=z['third'][b],repeat_third=z['third'][s],locked=kept['full'],repeat_locked=kept['repeat'],held_u=Y.tolist(),our_u=uu['full'],repeat_u=uu['repeat'],advance_u=uu['advance'],forecast=fc,post=post)
 rr=next(a for a in read(out/'exit.json')['workers'] if a['i']==i);assert Counter(rr['n'])==root and Counter(rr['cost'])==cost
 return dict(i=i,roots=root,cost=cost,mech=mech,metrics=M,pairs=pairs,splits=mix,examples=examples)
def main():
 mode,name=sys.argv[1:3];out=P/name;assert read(out/'exit.json')['complete'] and read(out/'start.json')['mode']==mode
 ids=modes(mode)
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(live,[(i,out,mode=='wire') for i in ids]))
 dump(out/'audited_live.json',dict(sources=rr,reader=sha(Path(__file__)),new_simulations=0));print([(v['i'],v['mech']['missed']) for v in rr])
if __name__=='__main__':main()
