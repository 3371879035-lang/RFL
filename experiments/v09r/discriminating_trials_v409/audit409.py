from pathlib import Path
import os,sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
P=Path(__file__).resolve().parent;V8=P.parent/'practice_allocation_v408';V7=P.parent/'sleep_lessons_v407';sys.path[:0]=[str(V8/'leave_decision'),str(V8),str(V7)]
import numpy as np,json,gzip
from audit407 import nsteps,reconstruct,uc,j,write,sha
from history409 import labels,record,symbol,rfeat
from learner407 import design,model
from portable408 import Policy
from leave408 import empirical
from inquiry409 import Bank,Teacher
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
MARK={'issue_B','slate','predict_before_trial','nominate_after_probe','choose_last','fixed_before_future'}
def natives(d):
 raw={};marks={};cnt=Counter()
 with gzip.open(d/'native.jsonl.gz','rb') as f:
  for num,l in enumerate(f):
   v=json.loads(l);k,stage,t=v[:3]
   if t in ('episode','edit','ref'):
    key=k,v[3];assert key not in raw;raw[key]=(v,num);cnt.update(episodes=1,steps=nsteps(v),conditional_edits=int(t=='edit'),refs=int(t=='ref'))
   elif t in MARK:
    key=k,v[3],t;assert key not in marks;marks[key]=v,num
 assert cnt==Counter(j(d/'usage.json')['native'])
 return raw,marks,cnt
def root(k,r,raw,mks):
 h,g=r['h'],r['g'];(bb,bi),(rf,ri)=[raw[k,v] for v in r['first']];assert bb[4:6]==rf[4:6]==[h,-1] and r['failed']==(not bool(bb[8]&g));assert mks[k,h,'issue_B'][1]<min(bi,ri)
 if 'opts' not in r:
  assert (k,h,'slate') not in mks and (k,h,'predict_before_trial') not in mks;return bb,{}
 o=r['opts'];s,mi=mks[k,h,'slate'];assert s[4]==o and max(bi,ri)<mi and len(o)==len(set(map(tuple,o)))==6 and all(t>=4 and a!=b and bb[10][t]==a for t,a,b in o);return bb,{'offer':mi}
def trial(k,r,t,ev,raw,low,high):
 (b,bx),(rf,ri)=[raw[k,i] for i in ev['ids'][:2]];h,g=r['h'],r['g'];assert low<min(bx,ri)<=max(bx,ri)<high and b[4:6]==rf[4:6]==[h,t]
 yy={};ss={}
 for q,id in ev['ids'][2].items():
  e,ix=raw[k,id];assert low<ix<high;key=int(q);yy[key]=reconstruct(b,rf,e,r['opts'][key],g);ss[key]=nsteps(b)+nsteps(rf)+nsteps(e)
 assert yy=={int(q):z for q,z in ev['y'].items()} and ev['base']==[int(bool(b[8]&g)),uc(b[8],rf[6][7],g)]
 return yy,ss
def equiv(a,b):np.testing.assert_allclose(a,b,atol=2e-8,rtol=2e-10)
def independent_labels(Y):
 n=len(Y);P0=np.zeros((n,6,60));V0=np.zeros((n,6));ix=np.arange(n)[:,None];ca=np.arange(6)[None,:]
 for tape in range(3):
  c,u,g=Y[:,tape].astype(int).transpose(2,0,1);si=c*15+(2+u)*3+1+g;P0[ix,ca,si]+=1/3
 v=Y[:,3:,:,1].astype(float)
 for a in range(4):
  for b in range(4):
   for c in range(4):
    if a!=b and b!=c and a!=c:V0+=((v[:,a]+v[:,b])>0)*v[:,c]/24.
 return P0,V0
def apart(args):
 out,i,wire=args;md=out/'models'/str(i);a={k:np.load(md/(k+'.npz'),allow_pickle=False) for k in 'UT'};ct=Counter();nc=Counter();pos=Counter();seen=set();offset=Counter();sample={}
 for dp in sorted((out/'capture'/str(i)).glob('*_practice')):
  raw,mks,cost=natives(dp);ct.update(cost)
  for k in 'UT':
   for r in j(dp/(k+'_cases.json')):
    h,g,rt=r['h'],r['g'],r['rt'];idx=offset[k];lo=95140900000 if wire else 91140900000;assert lo<=rt<lo+100000000 and (k,rt) not in seen;seen.add((k,rt))
    bb,z=root(k,r,raw,mks);nc.update(ordinary=1,failed=int(r['failed']),eligible=int(bool(z)))
    if not z:continue
    assert len(r['tapes'])==7;ev=[]
    for t,f in enumerate(r['tapes']):
     y,_=trial(k,r,t,f,raw,z['offer'],10**14);assert set(y)==set(range(6));ev.append([y[a] for a in range(6)])
    rt1,R,X,Y=record(rt,bb[9],g,r['opts'],ev);f=a[k]
    # Caches below avoid decompressing an NPZ member per row.
    if k not in sample:sample[k]={name:f[name] for name in ('ids','R','X','Y','w','A','B')}
    D=sample[k];assert int(D['ids'][idx])==rt1 and np.array_equal(D['Y'][idx],Y);equiv(D['R'][idx],R);equiv(D['X'][idx],X);offset[k]+=1
 for k,d in sample.items():
  assert offset[k]==len(d['ids']);pp,vv=independent_labels(d['Y']);r1,r2=labels(d['Y']);equiv(r1,pp);equiv(r2,vv);x=d['X'].reshape(-1,81);Y=np.concatenate([pp,vv[:,:,None]],axis=2).reshape(-1,61)
  A=np.eye(81)*6+x.T@x/6;b=x.T@Y/6;equiv(A,d['A']);equiv(b,d['B']);equiv(np.linalg.solve(A,b),d['w']);pos.update(roots=offset[k],distinct_diagnostic_symbols=int(np.count_nonzero(pp.sum((0,1)))))
 meta=j(md/'end.json');assert ct==Counter(meta['native']) and nc==Counter(meta['counts']);return dict(i=i,cost=ct,n=nc,bank=dict(offset),training_seconds=meta['seconds'])
ROLES=['learned','decision_value','information','uniform','direct_repeat','mask_receipt','legacy4','legacy6','parent_constant']
def compare(v,delta,n=1):
 v.update(n=n,sum=float(delta),win=int(delta>0),loss=int(delta<0),tie=int(delta==0))
def brier(p,targ):
 a=np.arange(len(p))[None,:];return float((1+(p*p).sum(1)-2*p[a,targ]).mean())
def checkb(args):
 out,i,wire=args;home=P/j(out/'start.json')['A'];md=out/'models'/str(i);inp=j(md/'inputs.json');b={};old={};teachers={k:Teacher() for k in 'UT'};means={}
 for k in 'UT':
  hfile=home/'models'/str(i)/(k+'.npz');assert sha(hfile)==inp[k]['history'];b[k]=Bank.load(hfile);old[k]=Policy(V8/'feedback408',i,k);means[k]=inp[k]['old_mean']
  assert sha(V8/'feedback408'/f'{i}_{k}.npz')==inp[k]['old'] and sha(V8/'leave_decision'/'trial1'/'models'/str(i)/(k+'.npz'))==inp[k]['oldgate']
 roles=defaultdict(Counter);cmps=defaultdict(Counter);di=Counter();seen=set();phase_counts={};costs={};examples={};distrib={};half={};dose=defaultdict(Counter)
 for phase in ('trial','blind'):
  nc=Counter();cc=Counter();room=Counter()
  dirs=sorted((out/'capture'/str(i)).glob('*_'+phase))
  for iw,dp in enumerate(dirs,1):
   raw,mark,cost=natives(dp);cc.update(cost);cards=j(dp/'cards.json')
   for k in 'UT':
    W=old[k].prepare(cards[k]);assert len(set(cards[k]))==16;batch=[]
    for r in j(dp/(k+'_cases.json')):
     h,rt,g=r['h'],r['rt'],r['g'];lo=(95140900000 if wire else 91140900000)+(1 if phase=='trial' else 2)*1000000000;assert lo<=rt<lo+100000000 and (k,rt) not in seen;seen.add((k,rt))
     bb,z=root(k,r,raw,mark);nc.update(ordinary=1,failed=int(r['failed']),eligible=int(bool(z)))
     if not z:continue
     opt=r['opts'];prom,qi=mark[k,h,'predict_before_trial'];no,ai=mark[k,h,'nominate_after_probe'];se,si=mark[k,h,'choose_last'];lk,li=mark[k,h,'fixed_before_future']
     assert z['offer']<qi<ai<si<li and prom[4]==r['promise'] and no[4:]==[r['nom'],r['allnom']] and se[4:]==[r['sec'],r['allnom']] and lk[4:]==[r['keep'],r['branch']]
     Ys=[];ss=[];Bs=[]
     for t,(tape,low,high) in enumerate([(r['probe'],qi,ai),(r['one'],ai,si),(r['two'],si,li)]+[(f,li,10**14) for f in r['future']]):
      u,c=trial(k,r,t,tape,raw,low,high);Ys.append(u);ss.append(c);Bs.append(tape['base'])
     u0,u1,u2=Ys[:3];assert set(u0)==set(range(6)) and len(Ys)==(7 if phase=='trial' else 11) and all(set(u)==set(range(6)) for u in Ys[3:])
     tape=np.asarray([[row[c] for c in range(6)] for row in Ys[3:]],int);Y=tape[:,:,1].mean(0);G=tape[:,:,2].mean(0);base=np.mean(Bs[3:],axis=0);odd=tape[::2,:,1].mean(0);even=tape[1::2,:,1].mean(0)
     cases=b[k].from_public(bb[9],g,opt);pr=r['promise'];assert pr['digest']==cases.digest();equiv(pr['prior'],cases.prior);equiv(pr['rawQ'],cases.qval);equiv(pr['info'],cases.info)
     th=teachers[k];eq=cases.qval+(cases.f@th.w if th.w is not None else 0.);equiv(pr['learned'],eq)
     prev=old[k].begin_failure(W,bb[9],g,opt[:4]);p,vmat=model(W,design(bb[9],g,opt));m=p.mean(1,keepdims=True);oldq=int(np.argmax(np.sum(p*np.log(p/m),axis=(1,2))));qr=cases.proposals(th.w,pr['coin']);qr.update(legacy4=prev.q,legacy6=oldq,parent_constant=prev.q);assert qr==pr['q']
     actual=[];posts=[]
     for q in range(6):
      po=cases.w*cases.p[:,q,symbol(u0[q])];po/=po.sum();posts.append(po);actual.append(int(np.argmax(po@cases.v)))
     assert actual==r['allnom'];nom={role:actual[q] for role,q in qr.items()};nom['direct_repeat']=nom['mask_receipt']=cases.direct
     for name,num in [('legacy4',4),('legacy6',6)]:
      q=qr[name];prh=p[q,:,u0[q][0]];w=prh[0]/np.sum(prh);scores=vmat[:num]@np.array([w,1-w]);scores[q]=.5*(scores[q]+u0[q][1]);nom[name]=int(scores.argmax())
     nom['parent_constant']=prev.after_diagnostic(u0[prev.q]);sec=dict(nom);sec['parent_constant']=prev.after_first_whole(u1[nom['parent_constant']]);assert nom==r['nom'] and sec==r['sec']
     kk={n:a if u1[a][1]+u2[a][1]>0 else -1 for n,a in nom.items() if n!='parent_constant'};aa=cases.direct;kk['direct_repeat']=aa if u0[aa][1]+u1[aa][1]+u2[aa][1]>0 else -1
     a,aa=nom['parent_constant'],sec['parent_constant'];M=prev.after_second_whole(u2[aa]);E=empirical(a,u1[a][1],aa,u2[aa][1]);kk['parent_constant']=M if means[k]>0 else E;assert kk==r['keep']
     branch=[a if u1[a][1]+u2[a][1]>0 else -1 for a in actual];assert branch==r['branch'];jv=lambda a,v:float(v[a]) if a>=0 else 0.;credit=np.array([jv(a,Y) for a in branch]);equiv(credit,r['credit'])
     room.update(n=1,different_nom=int(len(set(actual))>1),different_kept=int(len(set(branch))>1),different_future=int(np.ptp(credit)>0))
     if phase=='trial':
      batch.append((cases.f,credit,cases.qval));continue
     qhalf=int(np.argmax(cases.qval+cases.f@half[k]));qh=(qr['decision_value'],qhalf,qr['learned']);v0,vh,vf=[float(credit[q]) for q in qh]
     for nm,left,right in [('half-zero',vh,v0),('full-half',vf,vh),('full-zero',vf,v0)]:compare(dose[nm],left-right)
     dose['level'].update(n=1,zero=v0,half=vh,full=vf,changed_zero_half=int(qh[0]!=qh[1]),changed_half_full=int(qh[1]!=qh[2]))
     vals={};nval={};target=((tape[:,:,0]*5+tape[:,:,1]+2)*3+tape[:,:,2]+1)
     for role,q in qr.items():
      a,b1,sel=nom[role],sec[role],kk[role];vals[role]=jv(sel,Y);nval[role]=Y[a];u=vals[role];zv=roles[role];zv.update(n=1,kept=int(sel>=0),help=int(u>0),harm=int(u<0),kept_tie=int(sel>=0 and u==0),gain=u,goal=float(base[0]+jv(sel,G)),utility=float(base[1])+u,first_positive=int(Y[a]>0),nom_gain=float(Y[a]),outside4=int(a>=4),steps=ss[0][q]+ss[1][a]+ss[2][b1],qout=int(q>=4))
      if role in ('learned','decision_value','information','uniform'):
       ix=np.flatnonzero(np.arange(6)!=q);post=posts[q];pp=np.einsum('r,rqo->qo',post,cases.p)
       zv.update(change=int(a!=cases.direct),nom_better=int(Y[a]>Y[cases.direct]),nom_worse=int(Y[a]<Y[cases.direct]),shift=.5*float(abs(post-cases.w).sum()),prior_brier=brier(cases.marg[ix],target[:,ix]),post_brier=brier(pp[ix],target[:,ix]),brier_gain=brier(cases.marg[ix],target[:,ix])-brier(pp[ix],target[:,ix]),anticipated_swap=float(cases.switch[q]))
     for side in ROLES:
      if side=='learned':continue
      key='learned-'+side;c=cmps[key];delta=vals['learned']-vals[side];compare(c,delta)
      c.update(qdiff=int(qr['learned']!=qr[side]),nomdiff=int(nom['learned']!=nom[side]),leavediff=int(kk['learned']!=kk[side]),odd=jv(kk['learned'],odd)-jv(kk[side],odd),even=jv(kk['learned'],even)-jv(kk[side],even),goal=jv(kk['learned'],G)-jv(kk[side],G))
     q=qr['learned'];a=nom['learned'];c0=credit[q];dif=float(np.ptp(credit));di.update(n=1,positive4=int(Y[:4].max()>0),positive6=int(Y.max()>0),all_6_tapes_terminal_zero=int(not np.any(tape[:,:,1])),local_move_when_all_zero=int(not np.any(tape[:,:,1]) and np.any(tape[:,:,0]==3)),any_better_query=int(dif>0),future_diff_nom=int(len(set(actual))>1),mean_random=float(credit.mean()),oracle=float(credit.max()),value_chosen=float(c0),source_cases=len(cases.ids),has_competing_examples=int(len(pr['hyp'])>1),learned_best_when_decisive=int(dif>0 and c0==credit.max()),mi_best_when_decisive=int(dif>0 and credit[qr['information']]==credit.max()),learned_vs_random=float(c0-credit.mean()),analytic_vs_random=float(credit[qr['decision_value']]-credit.mean()))
     di.update(top_history_changed=int(np.argmax(posts[q])!=np.argmax(cases.w)),actual_was_most_expected=int(symbol(u0[q])==int(cases.marg[q].argmax())))
     if Y.max()>0:
      if not np.any(Y[np.asarray(actual)]>0):loss_stage='positive_but_no_query_nominates_it'
      elif credit.max()<=0:loss_stage='some_query_nominates_good_but_no_acceptance'
      elif c0<=0:loss_stage='good_branch_exists_but_question_missed'
      else:loss_stage='good_branch_selected'
      di[loss_stage]+=1
     for key,cond in [('advice_helped',vals['learned']>vals['mask_receipt']),('advice_hurt',vals['learned']<vals['mask_receipt']),('new_probe_won',vals['learned']>vals['information'] and q!=qr['information']),('new_probe_lost',vals['learned']<vals['information'] and q!=qr['information'])]:
      if cond and key not in examples:
       prepost=[]
       for hid,wpre,n0,*_ in pr['hyp']:
        hi=int(np.flatnonzero(cases.ids==hid)[0]);prepost.append(dict(history=hid,preferred=opt[n0],prior=wpre,expected_probability_of_actual=float(cases.p[hi,q,symbol(u0[q])]),posterior=float(posts[q][hi])))
       examples[key]=dict(i=i,k=k,rt=rt,query=opt[q],q=q,observed=u0[q],prior=cases.direct,nom=a,trial1=u1[a],trial2=u2[a],nom_op=opt[a],prior_op=opt[cases.direct],kept=kk['learned'],gain=vals['learned'],masked=vals['mask_receipt'],mi_return=vals['information'],promised_branches=pr['pred'],hyp=pr['hyp'],hypothesis_update=prepost,posterior_shift=r['post_shift'])
    if phase=='trial':
     teachers[k].add(batch)
     if iw==max(1,len(dirs)//2):half[k]=teachers[k].w.copy()
  phase_counts[phase]=dict(nc);costs[phase]=dict(cc);distrib[phase]=dict(room)
  if phase=='trial':
   for k,th in teachers.items():
    with np.load(md/(k+'_teacher.npz')) as f:equiv(th.b,f['b']);equiv(th.A,f['A']);equiv(th.w,f['w']);assert th.n==f['n']
 meta=j(md/'exit.json');assert all(Counter(v)==Counter(meta['native'][k]) for k,v in costs.items()) and phase_counts==meta['counts'];return dict(i=i,roles=roles,pairs=cmps,detail=di,options=distrib,examples=examples,counts=phase_counts,native=costs,seconds=meta['seconds'],dose=dose)
def main():
 stage,run=sys.argv[1:3];out=P/run;end=j(out/'exit.json');st=j(out/'start.json');assert end['complete'];wire=st['mode']=='wire';assert all(sha((P/name) if (P/name).exists() else (V7/name if (V7/name).exists() else V8/name))==h for name,h in st['sha'].items())
 with ProcessPoolExecutor(min(int(os.environ.get('RFL409_AUDIT_WORKERS','6')),len(st['sources']))) as ex:rr=list(ex.map(apart if stage=='A' else checkb,[(out,i,wire) for i in st['sources']]))
 write(out/(sys.argv[3] if len(sys.argv)>3 else 'audited.json'),dict(stage=stage,sources=rr,wall=end['wall']));print([(v['i'],v.get('n',v.get('counts'))) for v in rr],flush=True)
if __name__=='__main__':main()

