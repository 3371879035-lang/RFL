"""Does one real-world paired lesson change the next decision on a different root?"""
from ratetest393 import *
from fact393 import score
MASK=np.array([[0]+[(s>>j)&1 for j in range(8)] for s in range(1,256)],float)
NAMES=('no_answer','disagreement','decision_value','old')
def changes(y,z):
 return 3*((((z&1)>0).astype(int)-((y&1)>0).astype(int))+1)+((((z&2)>0).astype(int)-((y&2)>0).astype(int))+1)
def atom(net,x,h,b0):
 n=len(x);s=np.arange(16);b=s//4;y=s%4;z=np.arange(4);table=np.eye(9)[changes(y[:,None],z[None,:])].reshape(64,9);out=[]
 with torch.no_grad():
  for m,u in zip(net.ms,net.xs(x,h)):
   q,v,p=[o.softmax(-1).numpy() for o in m(u)]
   for cc in (v[:,b,:,:],np.take_along_axis(p,np.broadcast_to((y[:,None]^z)[None,:,None,:],p.shape),3)):
    joint=(q[:,:,None,None]*cc).transpose(0,2,1,3).reshape(n,4,64);a=joint@table;a[np.arange(n),b0]=0;a[np.arange(n),b0,4]=1;out.append(a)
 return np.stack(out,2)
def candidates(sourcepr,srcmenu,base,d,tar_menu):
 ia=np.flatnonzero(~srcmenu);tt=[int(base)]+np.flatnonzero(~tar_menu).tolist();val=d[tt].astype(float);val[0]=0;prior=np.full(4,.25);avg=val@prior;before=int(np.argmax(avg));probs=np.clip(np.einsum('ahj,qj->aqh',sourcepr[ia],MASK),0.,1.);lo=probs.min(2);hi=probs.max(2);dis=hi-lo;pos=(probs*.25)@val.T;neg=((1-probs)*.25)@val.T;expected=np.maximum(0.,pos.max(2)+neg.max(2)-avg.max());ms=expected.max()
 def get(target):
  mask=expected>=ms-1e-12 if target else np.ones(expected.shape,bool);wr=np.unravel_index(np.argmax(np.where(mask,dis,-np.inf)),mask.shape);ai,q0=wr;prob=probs[wr];iy=int(np.argmax(pos[wr]));ino=int(np.argmax(neg[wr]));return dict(a=int(ia[ai]),S=np.flatnonzero(MASK[q0]).tolist(),p=prob.tolist(),V=float(expected[wr]),spread=float(dis[wr]),no=tt[ino],yes=tt[iy])
 return dict(no_answer=tt[before],expert_disagreement=len(set(np.argmax(val,axis=0)))>1,positive_value=bool(ms>1e-10),disagreement=get(False),decision_value=get(True))
class Next:
 def __init__(self,net,w,old=False):self.net=net;self.w=np.array(w);self.old=old
 def first(self,x,p):return p
 def act(self,e,d,g,b,m):return b if self.old else choose((d*self.w).sum(2),m,b)
def joblesson(arg):
 i,r,c,wire=arg;B.setup_cpu();torch.set_num_threads(1);st=Work.__new__(Work);st.i=i;st.c=c;st.st=Study391(i,c,r);st.d=st.st.d;st.md=glob(i);st.f={k:load_f(i,k) for k in K};st.co=Counter();nets={k:hprior(k,H/'fact1'/str(i),fit_data(i,k)[0]) for k in K};T=defaultdict(Counter);C=defaultdict(Counter);E={};rawcost=Counter()
 for j in range(1 if wire else 4):
  Q,state,d=st.panels('blind',j);Z={};pros={};S={};bought={};act={};obs={};outcomes0={}
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw,gzip.open(d/'first_tries.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
   lab=Lab(st.st,raw)
   for k,z in Q.items():
    p=z['p0'];n=len(p);ii=np.arange(n);ss=lab.scout(z,st.f[k],st.md[k],[(int(v),) for v in p]);base=np.maximum(0,ss['base'][ii,p]);menu=ss['menu'][ii,p];x=ss['xx'][ii,p];net=nets[k];g=z['g'];e,dy=net.predict(x,z['past'],g,base);pr=atom(net,x,z['past'],base);assert np.allclose(pr.sum(3),1,atol=3e-6) and np.allclose(pr[:,:,:,4],e[:,:,:,0],atol=2e-6);rng=np.random.default_rng(39329817+i*2983+j*157+int(k=='T'));sig=np.c_[dy.reshape(n,-1),e[:,:,:,0].reshape(n,-1)];sig=(sig-sig.mean(0))/(.1+sig.std(0));pp0=[];at=[]
    for goal in np.unique(g):
     rows=rng.permutation(np.where((g==goal)&ss['reach'][ii,p]&(~menu).any(1))[0]);h=len(rows)//2;left=rows[:h].tolist()
     for t in rows[h:2*h]:
      ix=np.argmin(np.sum((sig[left]-sig[t])**2,axis=1));s=left.pop(ix);y=candidates(pr[s],menu[s],base[t],dy[t],menu[t]);assert z['ids'][s]!=z['ids'][t] and z['g'][s]==z['g'][t];pp0.append(dict(s=int(s),t=int(t),source_root=int(z['ids'][s]),target_root=int(z['ids'][t]),**y));at.extend((s,t))
    assert len(set(at))==len(at);Z[k]=(ss,base,menu,dy);pros[k]=pp0
    for nm,v in dict(base=base,menu=menu,reach=ss['reach'],nom=ss['nom'],atoms=pr,delta=dy).items():S[k+'_'+nm]=v
   npz(d/'before_lessons.npz',**S);put(d/'questions_and_possible_actions.json',pros)
   for k,z in Q.items():
    ss,b,m,dy=Z[k];bought[k]=[];act[k]=[];obs[k]=[];outcomes0[k]=[];p=z['p0']
    for ex in pros[k]:
     s=ex['s'];t=ex['t'];row={};plans={};decision={}
     for nm in ('decision_value','disagreement'):
      q=ex[nm];a=q['a'];pp=int(p[s]);receipt=lab.buy(z,ss,s,{pp:[b[s],a]});zo,za=receipt['bt'][pp][b[s]],receipt['bt'][pp][a];atom0=int(changes(np.asarray(zo),np.asarray(za)));yes=atom0 in q['S'];lik=np.array(q['p']) if yes else 1.-np.array(q['p']);assert lik.sum()>0;w=lik/lik.sum();answer=q['yes' if yes else 'no'];row[nm]=dict(receipt=receipt,fact=atom0,yes=yes);plans[nm]=dict(w=w.tolist(),a=answer);decision[nm]=(answer,receipt['bill'])
     v=ex['no_answer'];plans['no_answer']=dict(w=[.25]*4,a=v);plans['old']=dict(w=[.25]*4,a=int(b[t]));bought[k].append(row);act[k].append(plans)
   put(d/'actual_lessons.json',bought);put(d/'issued_next_actions.json',act)
   for k,z in Q.items():
    ss,b,m,dy=Z[k];p=z['p0'];net=nets[k];stt=C[k]
    for u,ex in enumerate(pros[k]):
     s,t=ex['s'],ex['t'];plans=act[k][u];R0=bought[k][u];g=int(z['g'][t]);bits={}
     for nm,plan in plans.items():
      r1=real(st.st,k,z,t,Next(net,plan['w'],nm=='old'),st.f[k],st.md[k],log,nm);assert r1['cmd']==plan['a'] and r1['p']==p[t];bits[nm]=r1
     receipt=lab.buy(z,ss,t,{int(p[t]):range(4)});audit=np.array(receipt['bt'][p[t]]);Y=score(receipt['B'],audit,g);obs[k].append(bits);outcomes0[k].append(receipt)
     assert all(q['bits']==audit[q['cmd']] for q in bits.values());C0=stt;C0.update(pairs=1,expert_disagreement=int(ex['expert_disagreement']),positive_value=int(ex['positive_value']),changed_question=int((ex['decision_value']['S'],ex['decision_value']['a'])!=(ex['disagreement']['S'],ex['disagreement']['a'])),possible_different_actions=int(ex['decision_value']['yes']!=ex['decision_value']['no']))
     for nm,plan in plans.items():
      v=T[k+'/'+nm];act0=plan['a'];old=int(b[t]);a0=plans['no_answer']['a'];y=int(Y[act0]);no=int(Y[a0]);br=int(Y[old]);pay=(0 if nm=='old' else R0['decision_value' if nm=='no_answer' else nm]['receipt']['bill']);v.update(n=1,changed=int(act0!=a0),helped=int(y>no),harmed=int(y<no),net_vs_ignore=y-no,net_vs_old=y-br,probe_steps=pay,one_path_steps=bits[nm]['steps']);v.update(would_help_on_original=int(y>br),would_harm_on_original=int(y<br))
      ek=k+'/'+nm+('/better' if y>no else '/worse' if y<no else '/changed_same')
      if nm not in ('old','no_answer') and act0!=a0 and ek not in E:E[ek]=dict(source=i,goal=g,question=ex[nm],asked_root=ex['source_root'],next_root=ex['target_root'],factual_atom=R0[nm]['fact'],old_source_terminal=R0[nm]['receipt']['bt'][p[s]][b[s]],new_source_terminal=R0[nm]['receipt']['bt'][p[s]][ex[nm]['a']],w=plan['w'],next_old=old,no_answer=a0,after_answer=act0,next_terminals=audit.tolist(),reference=receipt['B'],delta=y-no)
   put(d/'next_first_attempts.json',obs);put(d/'next_slate.json',outcomes0);rawcost.update(lab.cost)
  st.st.s.free(state)
 out=dict(source=i,actions=T,coverage=C,examples=E,native=rawcost);put(st.d/'summary.json',out);return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=H/('lesson_wire2' if w else 'lesson1');r.mkdir();c=js(H/'fact1/start.json')['cfg'];c['starts']['blind']=2191000000 if w else 2201000000;c['phases']['blind']=190 if w else 650;c['sources']=[3] if w else list(range(8));put(r/'start.json',dict(cfg=c,pins={n:filehash(H/n) for n in ('lesson_receipt393.py','NEXT_CHOICE.md','fact393.py','fact1/readback_facts2/summary.json')}));ok=False;time0=time.monotonic();t=defaultdict(Counter);cc=defaultdict(Counter);cost=Counter();ex={}
 try:
  with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as workers:
   for v in workers.map(joblesson,[(i,r,c,w) for i in c['sources']]):
    for nm,ss in v['actions'].items():t[nm].update(ss)
    for nm,ss in v['coverage'].items():cc[nm].update(ss)
    for nm,ss in v['examples'].items():ex.setdefault(nm,ss)
    cost.update(v['native'])
  put(r/'summary.json',dict(actions=t,coverage=cc,native=cost,examples=ex));ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-time0))
if __name__=='__main__':main()
