from learn401 import *
from plant401 import Lab,V,utility,j,put,P,OLD,Trained
from interpret401 import Observer,estimate,confirm,receipt
import gzip,json,time
K=('U','T')
def candidate(v,B):return max([*list(a for a in range(4) if a!=B.n),5],key=lambda a:v[a])
def measured(S,a,b,cut):return receipt(S['arms'][a],S['arms'][b],S['Y'][a]-S['Y'][b],cut)
def arr(x):return x.tolist() if isinstance(x,np.ndarray) else x
class Study:
 def __init__(self,i,C,r):
  self.i=i;self.C=C;torch.set_num_threads(1);self.W=V.World(i,C,r);self.d=self.W.d;self.laws=j(V.LAST/'app1'/str(i)/'library.json');self.ip={k:V.init394(i,k)['augmented'] for k in K};self.old={k:Trained.load(OLD/'run2/portable'/str(i)/k,'live').model for k in K};self.L={k:Learning(i,k,C) for k in K};self.reader={k:Observer() for k in K};self.snaps={};self.block={};self.trial={k:Counter() for k in K};self.final={};self.mark('initial',0)
 def mark(self,tag,w):
  self.snaps[tag]={k:l.proposals()['calibrated'] for k,l in self.L.items()}
  for k,l in self.L.items():
   l.save(self.d,tag)
   with (self.d/(k+'_'+tag+'_observer.pkl')).open('xb') as f:pickle.dump(self.reader[k],f,protocol=5)
  put(self.d/(tag+'.json'),dict(w=w,steps={k:[l.R.steps,l.O.steps] for k,l in self.L.items()}))
 def freeze(self):
  for k,L in self.L.items():
   self.final[k]=max(self.trial[k],key=self.trial[k].get)
   with (self.d/(k+'_continue.pkl')).open('xb') as f:pickle.dump((L,self.reader[k]),f,protocol=5)
  put(self.d/'selection_before_blind.json',dict(selected=self.final,trial=self.trial))
 def full(self,E,h,roles,tape,tag):
  a=E.anchor(h,5)
  if a is None:return None
  ref=E.reference(a,tape);rs={};g=a['g']
  for nm,pol in roles.items():
   body=E.roll(a,tape,'option',CLOSE,None,tag+'/'+nm) if nm=='first_only' else E.roll(a,tape,'policy',None,pol,tag+'/'+nm);rs[nm]=[body['id'],utility(ref['bit'],body['bit'],g)]
  e0=int(a['b']);a0=E.anchor(h,5,e0)
  if a0 is not None:
   base=E.roll(a0,tape,'option',CLOSE,None,tag+'/native');rs['native']=[base['id'],utility(ref['bit'],base['bit'],g)]
  # This trial uses the original tape for all early arms. If the natural early action itself ended the task at step 4, do not invent its baseline.
  E.log('whole',a['id'],h,tag,ref['id'],rs);return rs
 def prepare(self,E,L,rng,order,practice,ph):
  cfg=self.C;items=[];used=set();sc=[]
  if practice:
   E.stage='experienced';pool=list(map(int,order[:cfg['scouts']]));used.update(pool)
   for h in pool:
    a=E.anchor(h,5)
    if a is None:continue
    rc=E.reference(a,-1);z=E.roll(a,-1,'policy',None,L.inc,'actual_experience');sc.append((h,a,rc,z));E.log('experienced',a['id'],rc['id'],z['id'],int(z['bit']&a['g']!=0))
   bad=[t for t in sc if not t[3]['bit']&t[1]['g']];rng.shuffle(bad);keep=bad[:max(0,cfg['study_cases']-1)];others=[t for t in sc if t[0] not in {v[0] for v in keep}];rng.shuffle(others);chosen=(keep+others)[:cfg['study_cases']]
   for n,(h,orig,rr,z) in enumerate(chosen):
    dc=z['dc'];when=dc[0] if dc else int(rng.integers(5,len(z['tr'])));a=E.anchor(h,when,source=z['id']);assert a is not None and z['tr'][when][0]+[z['tr'][when][1]]==a['frame'] and z['sub'][:when]==a['req'] and [v[2] for v in z['tr'][:when]]==a['did'];items.append((a,'actual_failure' if not z['bit']&a['g'] else 'ordinary_record'))
  else:
   for n,h in enumerate(order[:cfg['eval_cases']]):
    h=int(h);used.add(h);when=0 if n%2==0 else int(rng.integers(5,13));a=E.anchor(h,when)
    if a is not None:items.append((a,'proposal_trigger' if when==0 else 'scheduled'))
  return items,used
 def investigate(self,E,L,reader,items,rng,practice,nheld):
  book={};C=self.C;E.stage='pre_register'
  for a,typ in items:
   B,idx=L.bank.context(a['X'],L.RH);q,rank=B.query();qr=int(rng.choice([v for v in range(4) if v!=B.n]));x=a['X'];mx=L.RH.raw(x);old=candidate(B.prior,B);new=dict(a=a,typ=typ,B=B,idx=idx,q=q,qr=qr,prior=B.prior.copy(),issued=mx,old=old);book[a['h']]=new;E.log('question',a['id'],typ,q,qr,rank,old,B.prior,idx.tolist(),L.bank.keys[idx,1].tolist(),B.w.tolist(),L.inc.name)
  E.stage='first_experiment'
  for h,v in book.items():a=v['a'];v['s0']=E.slate(a,0,L.inc,'first',dense=practice)
  E.stage='nominate';groups=['adaptive','unread','history','random','first_only_read','copy','foreign']
  for h,v in book.items():
   B=v['B'];a=v['a'];matches=[hh for hh,o in book.items() if hh!=h and o['a']['g']==a['g'] and o['B'].n==B.n];foreign=min(matches,key=lambda hh:float(np.mean((book[hh]['a']['X'][96:131]-a['X'][96:131])**2))) if matches else None;v.update(plans={},foreign=foreign)
   for name in groups:
    if name=='foreign' and foreign is None:continue
    donor=book[foreign] if name=='foreign' else v;q=v['qr'] if name=='random' else v['q'];S=donor['s0'];ob=measured(S,q,5,donor['a']['cut']);mode='unread' if name=='unread' else ('history' if name=='history' else 'read');score,ww,fs=estimate(reader,B,a['X'],q,ob,mode);nom=candidate(score,B)
    if name=='copy':nom=q if ob[0]>=0 else WAIT
    bef=nom if score[nom]>1e-10 else CLOSE;v['plans'][name]=dict(q=q,where=donor['a']['id'],probe=ob,probe_ids=[S['ref']['id'],S['ids'][q],S['ids'][5]],score=score,w=ww,fs=fs,nom=nom,before=bef,mode=mode)
    E.log('nominate',a['id'],name,q,donor['a']['id'],ob,nom,bef,score)
  E.stage='independent_confirmation'
  for h,v in book.items():v['s1']=E.slate(v['a'],1,L.inc,'confirmation')
  E.stage='seal'
  for h,v in book.items():
   B=v['B'];a=v['a'];S=v['s1'];chosen={'always_close':4,'always_wait':5,'raw':int(B.plan(B.w)),'first_proposal':v['old']}
   for name,p in v['plans'].items():
    nom=p['nom'];o=measured(S,nom,4,a['cut']);af,ff=confirm(reader,B,p['w'],B.prior,p['score'],nom,p['probe'],o,p['mode']);pick=nom if af>1e-10 else CLOSE
    if name=='first_only_read':pick=p['before']
    if name=='copy':pick=nom if o[0]>0 else CLOSE
    p.update(conf=o,cids=[S['ref']['id'],S['ids'][nom],S['ids'][4]],post=af,ff=ff,final=pick);chosen[name]=pick;chosen[name+'_before']=p['before']
   v['chosen']=chosen;E.log('locked',a['id'],chosen,{n:[p['nom'],p['cids'],p['conf'],p['post']] for n,p in v['plans'].items()})
  E.stage='later_outcomes';results=[]
  for h,v in book.items():
   a=v['a'];B=v['B'];fut=[E.slate(a,2+t,L.inc,'future_'+str(t)) for t in range(nheld)];Y=np.stack([z['Y']-z['Y'][4] for z in fut]);pair=(v['s0'],v['s1']) if practice else (fut[0],fut[1]);ts=(0,1) if practice else (2,3);cross=[]
   for q,t in enumerate(ts):
    z=E.yoke(a,t,pair[1-q]['arms'][WAIT],'yoked_other_'+str(1-q));rr=pair[q];val=utility(rr['ref']['bit'],z['bit'],a['g']);cross.append([t,rr['ids'][5],pair[1-q]['ids'][5],z['id'],int(rr['Y'][5]-val)])
   if practice:
    # Predictions were issued before the two separate films. Only the still-later suffix provides the observer's target.
    L.new.append(v['s0']['D']);L.res.add(a['X'],v['issued'],Y.mean(0));L.add_channel(v['s0']['Y'],v['s1']['Y']);q=v['q']
    for name,stage in [('adaptive','read'),('unread','unread')]:
     p=v['plans'][name];ix=list(p['fs']);ff=np.stack([p['fs'][b] for b in ix]);reader.train(stage+'1',ff,Y.mean(0)[ix]-B.prior[ix]);reader.train(stage+'2',p['ff'],Y[:,p['nom']].mean()-p['score'][p['nom']])
   plans={name:{n:val for n,val in p.items() if n not in ('fs','ff','w')} for name,p in v['plans'].items()};results.append(dict(anchor=a['id'],root=a['rt'],h=h,cut=a['cut'],e=a['e'],nominal=B.n,typ=v['typ'],parent=L.inc.name,foreign=v['foreign'],indices=v['idx'],memroot=L.bank.keys[v['idx'],1],prior=v['prior'],raw_network=v['issued'],old=v['old'],q=v['q'],qrand=v['qr'],chosen=v['chosen'],plans=plans,future=Y,raw_slates=[[S['ref']['id'],S['ids']] for S in [v['s0'],v['s1'],*fut]],joint=[S['Y']-S['Y'][4] for S in [v['s0'],v['s1']]],yoked=cross))
  return results
 def ordinary(self,E,L,rng,sites,credits):
  assert len(sites);records=[];p0=E.ct['episodes'];n=0;last=None;E.stage='equal_episode_ordinary'
  while E.ct['episodes']-p0<credits:
   left=credits-(E.ct['episodes']-p0)
   if left==1 and last is not None:a,t,ref=last
   else:
    h=int(sites[n%len(sites)]);when=5 if n%3==0 else int(rng.integers(5,13));n+=1;a=E.anchor(h,when)
    if a is None:continue
    t=30000+n;ref=E.reference(a,t);last=a,t,ref
   n0=a['frame'][9];legal=[x for x in [0,1,2,3,4,5] if x!=n0];c=float(rng.random());op=int(rng.choice(legal)) if c<.60 else int(L.OH.act(a['X']));z=E.roll(a,t,'option',op,L.inc,'ordinary');val=utility(ref['bit'],z['bit'],a['g']);tar=np.full(5,np.nan,'f');bs=float('nan')
   if op==CLOSE:bs=val
   else:tar[4 if op==5 else op]=val
   L.ord_rows.append((a['X'],tar,bs));records.append([a['id'],op,ref['id'],z['id'],val])
  E.log('funded',credits,E.ct['episodes']-p0,records);assert E.ct['episodes']-p0==credits;L.ordinary_budget+=credits;return records
 def panel(self,ph,w):
  C=self.C;practice=ph=='practice';Z,_,d,up,co=self.W.panel(ph,w,C['practice_pool'] if practice else C['eval_pool']);ca=Counter({'up/'+k:int(v) for k,v in up.items()});ca.update(co);time0=time.monotonic()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in K:
    z=Z[k];b,_=V.public_rule(z,self.laws[k],self.ip[k]);E=Lab(self.W,C,k,z,b,ph,w,self.old[k],f);L=self.L[k];reader=self.reader[k];rng=np.random.default_rng(C['seed']+self.i*1093+w*997+(k=='T')*41+{'practice':0,'trial':103001,'blind':216073}[ph]);order=rng.permutation(np.flatnonzero(z['reach']));ns=C['review_cases'] if practice else C['eval_cases'];evals=order[:ns];tickets=order[ns:];ad=None;actual=[]
    put(d/(k+'_inputs.json'),dict(roots=z['ids'],g=z['g'],b=b,legal=z['legal'],full=evals))
    if practice and w%C['block']==0:
     self.block[k]=dict(cand=L.inc.child(L.RH,'candidate_'+str(w)),inc=L.inc,diff=0,n=0);self.block[k]['old']=L.inc.name
    if practice:
     bl=self.block[k];pol=dict(candidate=bl['cand'],incumbent=bl['inc'],first_only=None)
    else:
     pol=L.proposals();pol['first_only']=None
     if ph=='blind':
      for tag,pp in self.snaps.items():pol['dose_'+tag]=pp[k]
    E.stage='whole_'+ph;vals=Counter()
    for h in evals:
     rs=self.full(E,int(h),pol,-1,ph)
     if not rs:continue
     base=rs['first_only'][1];vals.update({nm:row[1]-base for nm,row in rs.items()})
     if ph=='blind':rs['selected']=rs[self.final[k]]
     actual.append([int(h),rs])
    if not practice and ph=='trial':self.trial[k].update({n:v for n,v in vals.items() if n!='native'})
    E.stage='investigation';start=E.ct['episodes'];s0=E.ct['steps'];items,used=self.prepare(E,L,rng,tickets,practice,ph);data=self.investigate(E,L,reader,items,rng,practice,1 if practice else C['held_repeats']);cred=E.ct['episodes']-start;steps=E.ct['steps']-s0;ordinary=[]
    if practice:
     L.receipts+=cred;s1=E.ct['steps'];ordinary=self.ordinary(E,L,rng,[h for h in tickets if int(h) not in used],cred);ca[k+'/ordinary_steps']+=E.ct['steps']-s1;ca[k+'/paired_steps']+=steps;ca[k+'/paired_credits']+=cred;ca[k+'/ordinary_credits']+=cred;L.optimize();reader.seal();bl['diff']+=vals['candidate']-vals['incumbent'];bl['n']+=len(actual)
     if (w+1)%C['block']==0:
      win=bl['diff']>0;L.reviewed+=1;L.accepted+=int(win)
      if win:L.inc=bl['cand'];L.refresh()
      ad=dict(candidate=bl['cand'].name,incumbent=bl['old'],n=bl['n'],diff=bl['diff'],adopted=win,result=L.inc.name)
    put(d/(k+'_evidence.json'),dict(full=actual,whole_gains=vals,cases=data,spent=cred,ordinary=ordinary,admission=ad));ca.update(E.ct)
  put(d/'cost.json',dict(counts=ca,seconds=time.monotonic()-time0));return ca

