from common414 import *
from actor414 import ARMS,Actor,DU,DG,observe
from infra410 import traces
from collections import defaultdict
def score(p,held):
 # one weight per candidate, then one per root, not 8 x independent tasks
 pp=p[np.arange(len(p))[None,:],held];goal=(DG[held]!=0);prob=p[:,DG!=0].sum(1);u=DU[held];mu=p@DU
 return np.array([-np.log(pp).mean(),((goal-prob)**2).mean(),((u-mu)**2).mean()])
def measure(i,out):
 M=Actor(H/'fit1'/'response_profiles.npz');F={a:Counter() for a in ARMS};op={a:Counter() for a in ARMS};ch=Counter();teach=Counter();cal=defaultdict(lambda:np.zeros(3));sam=Counter();ex={};space=Counter()
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  ts=traces(dp)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    ps=programs(r['opts']);m=len(ps);q=r['q'];s=r['s0'];oq=r['first_test']['y'][str(q)];A,B,K=r['A'],r['B'],r['lock'];te=r['held'];cols=sorted(map(int,te[0]['y']));V=np.zeros((8,m+1));G=V.copy();C=np.zeros((8,m),int)
    ar=np.array([[t['y'][str(j)] for j in cols] for t in te]);V[:,cols]=ar[:,:,1];G[:,cols]=ar[:,:,2];C[:,cols]=[[symbol(v) for v in x] for x in ar]
    half1=V[:4].mean(0);half2=V[4:].mean(0);val=V.mean(0);goal=G.mean(0)
    if r['census']:assert cols==list(range(m))
    for arm in ARMS:
     a,b,j=A[arm],B[arm],K[arm];pt=r['second']['y'][str(a)];nt=(pt[1],pt[2])==(0,0);v=float(val[j]);rb='repeat' if b==a else 'return_s' if b==s else 'other'
     sig=np.sign(V[:,a]-V[:,b]);diff=float(val[j]-val[K['v411']])
     F[arm].update(n=1,net=v,goal=goal[j],keeps=j>=0,useful=v>0,harmful=v<0,neutral_keeps=j>=0 and v==0,pair_A=a>=6,pair_B=b>=6,pair_kept=j>=6,pair_A_both_fired=a>=6 and len(r['second']['fire'][str(a)])==2,pair_held_net=v if j>=6 else 0,delta_vs_v411=diff,vs_v411_won=diff>0,vs_v411_lost=diff<0,A_neutral=nt,different_A_B=a!=b,any_distinct_terminal=bool(np.any(V[:,a]!=V[:,b]) or np.any(G[:,a]!=G[:,b])),both_halves_same_order=bool((half1[a]-half1[b])*(half2[a]-half2[b])>0))
     if nt:F[arm]['neutral_then_'+rb]+=1
     if r['census']:
      mask=(half1[:m]>half1[j])&(half2[:m]>half2[j]);test=mask.copy();test[list({q,a,b})]=False
      op[arm].update(census=1,twice_better_exists=bool(np.any(mask)),twice_better_never_tried=bool(np.any(test)))
    a=A['whole'];bw=B['whole'];bc=B['committed'];kw=K['whole'];kc=K['committed'];obs=r['second']['y'][str(a)];nt=(obs[1],obs[2])==(0,0);dx=float(val[kw]-val[kc]);changed=bw!=bc;rw=r['routes']['whole']
    ch.update(n=1,B_change=changed,keep_change=kw!=kc,better=dx>0,worse=dx<0,tie=dx==0,sum_gain=dx,neutral_cases=nt,neutral_B_change=nt and changed,neutral_keep_change=nt and kw!=kc,neutral_better=nt and dx>0,neutral_worse=nt and dx<0,neutral_net=dx if nt else 0.,half1_gain=float(half1[kw]-half1[kc]),half2_gain=float(half2[kw]-half2[kc]),predicted_recourse=r['fore']['information'],multi_route=len(set(rw))>1,matched_own_repeat=changed and bw==a)
    if changed:
     ow,oc=r['third']['y'][str(bw)],r['third']['y'][str(bc)];zz=ow[1:]==[0,0] and oc[1:]==[0,0]
     ch.update(changed_tests_both_final_neutral=zz,changed_test_same_keep=kw==kc,changed_test_both_keep_original=kw==kc==-1,changed_tests_both_neutral_some_held_improvement=zz and max(val[bw],val[bc])>0,changed_tests_both_neutral_some_held_harm=zz and min(val[bw],val[bc])<0)
    typ='win' if dx>0 else 'loss' if dx<0 else 'tie_different_test' if changed else ''
    if typ and typ not in ex:
     pack=lambda j:[r['opts'][z] for z in ps[j]] if j>=0 else []
     ex[typ]=dict(i=i,k=k,wave=dp.name,rt=r['rt'],q=pack(q),q_receipt=oq,proposed=pack(a),second_receipt=obs,full_third=pack(bw),precommitted=pack(bc),full_third_receipt=r['third']['y'][str(bw)],fixed_third_receipt=r['third']['y'][str(bc)],kept=pack(kw),fixed_kept=pack(kc),held=[val[kw],val[kc]])
    if not r['census']:continue
    ctx,x=encode(ts[k,r['h']],r['g'],r['opts'],ps);pi,P=M.law(ctx,x);w0=observe(pi,P,q,symbol(oq));w1=observe(w0,P,a,symbol(obs));pre=np.einsum('z,zmo->mo',w0,P);post=np.einsum('z,zmo->mo',w1,P);teach.update(cases=1,mean_l1=float(np.abs(w1-w0).sum()),changed_trigger=changed)
    for nm,js in [('all',np.arange(m)),('different_program',np.array([j for j in range(m) if j not in (q,a)])),('same_A',np.array([a]))]:
     if not len(js):continue
     for name,law in [('pre',pre),('post',post)]:cal[nm+'_'+name]+=score(law[js],C[:,js])
     sam[nm]+=1
    uhat=pre@DU
    for j in range(6,m):
     x0,x1=ps[j];v=V[:,j];v0,v1=V[:,x0],V[:,x1];h=val[j];add=uhat[x0]+uhat[x1];both=sum(len(t['fire'][str(j)])==2 for t in te)
     t2=r['opts'][x1][0];sw_on=sum(t2 in tape['fire'][str(j)] and t2 not in tape['fire'][str(x1)] for tape in te);sw_off=sum(t2 not in tape['fire'][str(j)] and t2 in tape['fire'][str(x1)] for tape in te)
     space.update(pairs=1,trials=8,nonadditive=int((v!=v0+v1).sum()),positive_with_neither_positive=int(((v>0)&(v0<=0)&(v1<=0)).sum()),negative_with_neither_negative=int(((v<0)&(v0>=0)&(v1>=0)).sum()),both_fire=both,second_trigger_enabled=sw_on,second_trigger_disabled=sw_off,direct_error=(h-uhat[j])**2,add_error=(h-add)**2,zero_error=h*h)
 return dict(i=i,flow=F,census=op,credit=ch,post_diag=teach,cal_sum={k:v.tolist() for k,v in cal.items()},cal_n=sam,space=space,examples=ex)
def total(out):
 aud=read(out/'audit.json');ids=read(out/'start.json')['ids']
 with ProcessPoolExecutor(len(ids)) as pool:rs=list(pool.map(measure,ids,[out]*len(ids)))
 F={a:Counter() for a in ARMS};op={a:Counter() for a in ARMS};cost={a:Counter() for a in ARMS};ch=Counter();sp=Counter();post=Counter();cs=defaultdict(lambda:np.zeros(3));ns=Counter();ex={};n=Counter();phys=Counter();per=[]
 for v,au in zip(rs,aud['by_source']):
  for arm in ARMS:F[arm].update(v['flow'][arm]);op[arm].update(v['census'][arm]);cost[arm].update(au['cost'][arm])
  for k,z in v['cal_sum'].items():cs[k]+=z
  ns.update(v['cal_n']);ch.update(v['credit']);sp.update(v['space']);post.update(v['post_diag']);n.update(au['counts']);phys.update(au['physical'])
  for k,z in v['examples'].items():ex.setdefault(k,z)
  per.append(dict(i=v['i'],count=au['counts'],net={a:v['flow'][a]['net']/v['flow'][a]['n'] for a in ARMS},credit=v['credit']))
 assert abs(ch['sum_gain']-(F['whole']['net']-F['committed']['net']))<1e-10
 dump(out/'metrics.json',dict(counts=n,physical=phys,credit=ch,flow=F,cost=cost,census=op,space=sp,post_diag=post,prediction={k:(z/ns[k.rsplit('_',1)[0]]).tolist() for k,z in cs.items()},score_order=['16-class natural log loss','goal flip Brier','single-trial utility MSE'],by_source=per,examples=ex))
 print('counts',n,'credit',ch,'net',{a:F[a]['net']/n['eligible'] for a in ARMS})
if __name__=='__main__':total(H/sys.argv[1])
