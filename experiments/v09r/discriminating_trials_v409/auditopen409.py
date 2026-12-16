from audit409 import *
from rotation409 import payoff
from open_policy409 import OpenInquiry
def options(bb,legal):return [(t,int(a),b) for t,a in enumerate(bb['sub']) if t>=4 for b in range(4) if b!=a and (t!=4 or legal[b])]
def work(args):
 out,i=args;meta=j(out/'start.json');wire=meta['mode']=='wire';corrected='stable409.py' in meta['sha'];src=P/meta['A'];bank={k:Bank.load(src/'models'/str(i)/(k+'.npz')) for k in 'UT'}
 if corrected:from stable409 import StableInquiry as Law
 else:Law=OpenInquiry
 MARK.update(['open_question','same_two','open_lock','context']);res=defaultdict(Counter);cmp=defaultdict(Counter);room=Counter();ct=Counter();nc=Counter();seen=set();ex={}
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  paths,m,cost=natives(dp);ct.update(cost)
  for k in 'UT':
   for r in j(dp/(k+'_cases.json')):
    h=r['h'];g=r['g'];rt=r['rt'];lo=(114140900000 if wire else 111140900000) if corrected else (104140900000 if wire else 101140900000);assert lo<=rt<lo+100000000 and (k,rt) not in seen;seen.add((k,rt))
    bb,s=root(k,r,paths,m);nc.update(ordinary=1,failed=int(r['failed']),eligible=int(bool(s)))
    if not s:continue
    o=r['all'];q0,qi=m[k,h,'open_question'];a0,ai=m[k,h,'same_two'];l0,li=m[k,h,'open_lock'];assert s['offer']<qi<ai<li and q0[4:6]==[o,r['q']] and a0[4]==r['nom'] and l0[4]==r['keep']
    ctx,_=m[k,h,'context'];assert ctx[8]==r['legal'];legal=options(dict(sub=bb[10]),r['legal']);assert len(o)==len(legal) and set(tuple(a) for a in o)==set(legal) and r['opts']==o[:6]
    scene=Law(bank[k],bb[9],g,o);equiv(scene.val,r['val']);equiv(scene.info,r['info']);qs=scene.ask(r['coin']);assert r['q']==qs
    if corrected:
     equiv(scene.gain,r['stable']);equiv(scene.gain,q0[8]);assert np.min(scene.gain)>=0 and np.max(abs(scene.val-scene.s.prior.max()-scene.gain))<1e-12
     room.update(raw_out=int(qs['raw_open']>=6),raw_out_no_strict=int(qs['raw_open']>=6 and scene.gain.max()==scene.gain[:6].max()),all_stably_zero=int(scene.gain.max()==0.),six_stably_zero=int(scene.gain[:6].max()==0.),new_q_differs=int(qs['raw_open']!=qs['open_value']),outside_strict=int(qs['open_value']>=6 and scene.gain.max()>scene.gain[:6].max()))
    rr=dict(r,opts=o);y0,s0=trial(k,rr,0,r['zero'],paths,qi,ai);y1,s1=trial(k,rr,1,r['one'],paths,ai,li);y2,s2=trial(k,rr,2,r['two'],paths,ai,li)
    nom={role:scene.read(role,q,y0[q]) for role,q in qs.items()};assert nom==r['nom'];keep={role:a if y1[a][1]+y2[a][1]+(y0[a][1] if role=='direct3' else 0)>0 else -1 for role,a in nom.items()};assert keep==r['keep']
    ys=[];base=[];ids=list(range(6))+[int(q) for q in qs.values() if q>=6];ids=sorted(set(ids))
    for t,f in enumerate(r['future'],3):
     y,_=trial(k,rr,t,f,paths,li,10**14);assert set(y)==set(ids);ys.append(y);base.append(f['base'])
    assert len(ys)==8;mat=np.array([[row[j] for j in range(6)] for row in ys]);U=mat[:,:,1];G=mat[:,:,2];Y=U.mean(0);goal=G.mean(0);base=np.mean(base,axis=0);v=payoff(U,G);V={};rot={};rn={};ii=np.arange(8)
    for role,q in qs.items():
     a,b=nom[role],keep[role];z=float(Y[b]) if b>=0 else 0.;V[role]=z
     aa=rn[role]=np.array([scene.read(role,q,row[q]) for row in ys]);off=3 if role=='direct3' else 0;rot[role]=float(v[ii,off,aa].mean())
     tt=res[role];tt.update(n=1,qoutside=int(q>=6),asks=int(q==a),adopt=int(b>=0),help=int(z>0),harm=int(z<0),flat=int(b>=0 and z==0),gain=z,goal=float(base[0]+(goal[b] if b>=0 else 0.)),nomhelp=int(Y[a]>0),nomgain=float(Y[a]),steps=s0[q]+s1[a]+s2[a],rot=rot[role],rot_goal=float(v[ii,off+1,aa].mean()))
    for role in qs:
     if role=='open_value':continue
     p=cmp['open_value-'+role];compare(p,V['open_value']-V[role]);p.update(asked_diff=int(qs['open_value']!=qs[role]),nom_diff=int(nom['open_value']!=nom[role]),rot=rot['open_value']-rot[role],rot_nom_diff=int(np.sum(rn['open_value']!=rn[role])))
    ext=int(qs['open_value']>=6);qn=qs['open_value'];an=nom['open_value'];direct=scene.s.direct;dw=V['open_value']-V['six_value'];dx=rot['open_value']-rot['six_value']
    room.update(n=1,legal=len(legal),outside=ext,expected_increase=float(scene.val[qn]-scene.val[:6].max()),outside_changed_nom=int(ext and an!=nom['six_value']),outside_changed_away_prior=int(ext and an!=direct),outside_win=int(ext and dw>0),outside_loss=int(ext and dw<0),outside_tie=int(ext and dw==0),outside_gain=float(ext*dw),outside_rot_gain=float(ext*dx),outside_leaves_differ=int(ext and keep['open_value']!=keep['six_value']),positive_opportunity=int(Y.max()>0))
    for name,tag in [('open_helped',dw>0),('open_hurt',dw<0),('transfer_helped',V['open_value']>V['self_open']),('transfer_hurt',V['open_value']<V['self_open'])]:
     if ext and tag and name not in ex:ex[name]=dict(i=i,k=k,root=rt,legal=len(o),open_test=o[qn],six_test=o[qs['six_value']],actual=y0[qn],before=o[direct],after=o[an],kept=keep['open_value'],retain_gain=V['open_value'],restricted_gain=V['six_value'],self_only_gain=V['self_open'],trial1=y1[an],trial2=y2[an])
 z=j(out/'exit.json')['workers'][meta['sources'].index(i)];assert ct==Counter(z['native']) and nc==Counter(z['counts'])
 return dict(i=i,n=nc,native=ct,roles=res,pairs=cmp,room=room,examples=ex)
def main():
 out=P/sys.argv[1];st=j(out/'start.json');assert j(out/'exit.json')['complete'] and all(sha(P/a)==b for a,b in st['sha'].items())
 with ProcessPoolExecutor(min(5,len(st['sources']))) as e:rr=list(e.map(work,[(out,i) for i in st['sources']]))
 write(out/'audited.json',dict(sources=rr,wall=j(out/'exit.json')['wall']));print([(r['i'],r['n']) for r in rr])
if __name__=='__main__':main()

