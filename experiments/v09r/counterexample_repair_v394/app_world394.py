from world394 import *
from hyp394 import match,apply
from app_net394 import AR,desc,decision,fit
import copy
CS=AR+('original_gate','unconditional','hold')
def reader_lib(i,c):
 d=E/'run1'/str(i);lines=(E/'run1/practice.jsonl').read_text(encoding='utf8').splitlines();cut=next(json.loads(x)['waves'] for x in lines if json.loads(x)['seconds']>=600);snap=js(d/'min_10.json');lib={}
 for k in K:
  seq=[]
  for j in range(cut):
   p=d/f'{j:03}_practice'/'new_explanations.json'
   if not p.exists():continue
   q=js(p).get(k+'/directed',{}).get('proposal')
   if q:seq.append((j,q))
  used=set();L=[]
  for j,q in reversed(seq):
   key=(q['u'],q['v'])
   if key in used:continue
   used.add(key);L.append(dict(wave=j,recipe=q))
   if len(L)==c['library']:break
  lib[k]=dict(frozen=snap[k+'/directed']['ret'],library=L,cut=cut,pin=filehash(d/'min_10.json'))
 return lib
def basis(z,st):
 ret=st['frozen'];raw=[v['recipe'] for v in st['library']];ops=[];pairs=[];features=[];index=defaultdict(list)
 for a in raw:
  b=copy.deepcopy(a);b['gate']=[];b['extra']=[];ops.append([b]+ret)
 for h in range(len(z['ids'])):
  if not z['reach'][h]:continue
  for j,r in enumerate(raw):
   if r['u']>=0 and not z['legal'][h,r['u']]:continue
   ii=len(pairs);index[h].append(ii);pairs.append((h,j));features.append(desc(z,h,j,r,ret))
 return ret,raw,ops,index,np.asarray(pairs,dtype=int).reshape(-1,2),np.asarray(features,np.float32)
def target(b,bit,g):return int(score(b,bit,g))
def count(out,n,v):out[n]+=int(v)
def one_source(arg):
 i,c,r=arg;w=World(i,c,r);lib=reader_lib(i,c);put(w.d/'library.json',lib);models={};chosen={};history={k:[] for k in K};allcost=Counter();stats=defaultdict(lambda:defaultdict(Counter));cases=defaultdict(dict)
 for ph,j in ([('practice',p) for p in range(c['train_panels'])]+[('trial',0)]+[('blind',v) for v in range(c['blind_panels'])]):
  if ph=='trial':
   fm={}
   for k in K:
    P=[p for p in history[k] if len(p['ids'])]
    if P:
     models[k],fm[k]=fit(P,c,c['rng']+911*i+71*(k=='T'))
     # Keep actual trained weights, feature scaling, architecture and independent fold counts.
     opt={nm:dict(weights=m['net'].state_dict(),mean=torch.as_tensor(m['mu']),std=torch.as_tensor(m['sd'])) for nm,m in models[k].items() if m is not None};torch.save(opt,w.d/(k+'_models.pt'))
    else:models[k]={n:None for n in AR};fm[k]={'N':0}
   put(w.d/'fit.json',fm)
  z0,rs,d,up,sc=w.panel(ph,j,None);pre={};en={};inter={};delta={};pkg={};CC=Counter({('up/'+key):v for key,v in up.items()});CC.update(sc);CC['panels']=1
  def exec1(k,z,h,mode,tag,rules=None):
   v,_=native.run(k,z,h,mode,tag,rules=rules);return v
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fh:
   native=Native(w,fh)
   for k,z in z0.items():
    ret,raw,ops,ix,pair,x=basis(z,lib[k]);n=len(z['ids']);roots=sorted(ix);rng=np.random.default_rng(c['rng']+i*3001+j*123+991*(k=='T')+{'practice':0,'trial':77197,'blind':132991}[ph]);draw=rng.permutation(roots).tolist();lf=rng.permutation(roots).tolist();lu=rng.permutation(roots).tolist();assigned={h:int(rng.choice(ix[h])) for h in roots};fold=(hashcode(z['ids'].tolist(),394831).astype(np.uint64)%2).astype(int);pc={}
    if ph!='practice':
     for h in range(n):
      im=ix.get(h,[]);ys=decision(models[k],x[im] if im else []);cmd={n:int(pair[im[s]][1]) if s>=0 else -1 for n,(s,_) in ys.items()};cmd.update(hold=-1,unconditional=int(pair[im[0],1]) if im else -1,original_gate=next((int(pair[v,1]) for v in im if match(raw[pair[v,1]]['gate'],z['x'][h])),-1));pc[h]=dict(cmd=cmd,pred={n:b for n,(_,b) in ys.items()})
    pre[k]=dict(roots=z['ids'].tolist(),candidate_cells=pair.tolist(),normal_order=draw,failure_lottery=lf,uniform_order=lu,assigned=assigned,fold=fold.tolist(),command=pc);pkg[k]=(ret,raw,ops,ix,pair,x)
   put(d/'before_tasks.json',pre)
   for k,z in z0.items():
    ret,raw,ops,ix,pair,x=pkg[k];go=z['g'];n=len(go);f=np.zeros(n,bool);es=[]
    for h in range(n):
     base=exec1(k,z,h,'policy','base',ret);b=exec1(k,z,h,'reference','reference');f[h]=not(int(base['bit'])&int(go[h]));es.append(dict(base=base,b=b,f=bool(f[h]),y=target(b['bit'],base['bit'],go[h])))
    en[k]=es;root=sorted(ix);N=len(root);CC[k+'/ordinary_attempts']+=n;CC[k+'/ordinary_steps']+=sum(v['base']['steps'] for v in es);CC[k+'/reference_steps']+=sum(v['b']['steps'] for v in es);P=pre[k];normal=P['normal_order'];failed=[h for h in P['failure_lottery'] if f[h]];s0=int(np.ceil(c['normal_sample']*N));s1=int(np.ceil(c['failure_sample']*len(failed)));direct=set(normal[:s0])|set(failed[:s1]);uniform=set(P['uniform_order'][:len(direct)]);pi=np.zeros(n);p0=s0/N if N else 0;p1=s1/len(failed) if failed else 0.;pi[root]=1-(1-p0)*(1-f[root]*p1);inter[k]=dict(D=sorted(direct),U=sorted(uniform),pi=pi.tolist(),NF=len(failed),N=N,ordinary=s0,extra_fail=s1)
   put(d/'ordinary.json',en);put(d/'intervention_draw.json',inter)
   for k,z in z0.items():
    ret,raw,ops,ix,pair,x=pkg[k];es=en[k];v0=pre[k];v1=inter[k];pd=set(v1['D']);pu=set(v1['U']);pi=np.array(v1['pi']);as0=v0['assigned'];go=z['g'];n=len(go);f=np.array([v['f'] for v in es],bool);paid={};V=np.full(len(pair),np.nan,np.float32);mask=np.zeros((len(pair),2),bool)
    for h in range(n):
     which=([as0[h]] if (h in pd or h in pu) else []) if ph=='practice' else ix.get(h,[])
     for t in which:
      j0=int(pair[t,1]);y=exec1(k,z,h,'policy','recipe/'+str(j0),ops[j0]);bit=y['bit'];y1=target(es[h]['b']['bit'],bit,go[h]);di=y1-es[h]['y'];V[t]=di;paid[t]=dict(h=h,candidate=j0,root=int(z['ids'][h]),path=y,delta=di)
      if ph=='practice':
       for g1,ds in enumerate((pd,pu)):
        if h in ds:
         mask[t,g1]=True;st='directed' if g1==0 else 'uniform';cc=stats['practice'][k+'/'+st];cc.update(dict(paid=1,steps=y['steps'],help=int(di>0),hurt=int(di<0),delta=di,after_failure=int(f[h]),after_success=int(not f[h])));CC[k+'/'+st+'_test_steps']+=y['steps']
    delta[k]=paid
    if ph=='practice' and len(pair):
     a=pair[:,0];qw=np.array([1/len(ix[t]) for t in a],np.float32);h0=dict(x=x,d=V,arm=mask,f=f[a],pi=pi[a].astype(np.float32),q=qw,fold=np.array(v0['fold'])[a],ids=z['ids'][a]);history[k].append(h0);npz(d/(k+'_learned_from.npz'),**h0)
    if ph=='practice':continue
    for h in range(n):
     ys=pre[k]['command'][h];cv=ix.get(h,[]);val={int(pair[t,1]):int(V[t]) for t in cv};val[-1]=0;cap=max(val.values());cmd=ys['cmd'];B0=es[h]['base'];root=int(z['ids'][h]);CLEAN=lambda j0:next((paid[v]['path'] for v in cv if pair[v,1]==j0),B0)
     for a,ask in cmd.items():
      g=val[ask];w1=CLEAN(ask);q=stats[ph][k+'/'+a];q.update(dict(n=1,eligible=int(bool(cv)),selected=int(ask>=0),behaviour_change=int((B0['req4'],B0['req5'])!=(w1['req4'],w1['req5'])),old_failed=int(f[h]),fixed_target=int(f[h] and (w1['bit']&int(go[h]))!=0),lost_target=int(not f[h] and (w1['bit']&int(go[h]))==0),higher=int(g>0),lower=int(g<0),delta=g,available=int(cap>0),opportunity_taken=int(g>0 and g==cap),steps=w1['steps'],available_net=cap))
      if a in AR:
       for t,(rd,pp,hh) in zip(cv,ys['pred'][a]):
        v=int(V[t]);q['feedback_pairs']+=1;q['brier_sum']+=(float(np.clip(pp,0,1))-int(v>0))**2+(float(np.clip(hh,0,1))-int(v<0))**2;q['delta_sqerr']+=(rd-v)**2
      if ph=='blind':
       if a!='hold':
        dc=g if chosen[k+'/'+a] else 0;qe=stats['deployed'][k+'/'+a];qe.update(dict(n=1,delta=dc,higher=int(dc>0),lower=int(dc<0),changed=int(chosen[k+'/'+a] and ask>=0)))
       ty='help' if g>0 else 'harm' if g<0 else 'skip_opportunity' if cap>0 and ask<0 else ''
       if ty:
        ky=f'{k}/{a}/{ty}'
        if ky not in cases:cases[ky]=dict(panel=j,root=root,proposed=cmd[a],prior=es[h],outcomes={str(int(pair[t,1])):paid[t] for t in cv},submitted_predictions=ys['pred'].get(a,[]))
   put(d/'paired_feedback.json',delta);cc=dict(CC,episodes=native.n,steps=native.steps);put(d/'physical_cost.json',cc);allcost.update(cc)
  if ph=='trial':
   chosen={key:q['delta']>0 for key,q in stats['trial'].items()};put(w.d/'chosen_before_blind.json',chosen)
 put(w.d/'summary.json',dict(source=i,stats=stats,cost=allcost,examples=cases,chosen=chosen));return i

