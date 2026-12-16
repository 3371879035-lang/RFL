from calibrate491 import *
from fork491 import pair,fork
import copy
VIEWS=['full','summary','sealed','wrong','repeat']
def wire(r):
 w=next(i for i in read('parity.json') if i['r']==r);z=prepare(r);a=arms(z,z['rep']);u=arms(z,z['ans']);assert a['sealed']==u['sealed'] and all(l['key']==z['key'] for l in a.values())
 m=blank();m['commit']=tuple(z['qs'][2]);h=policy(context(r),'rfl',m,read('linear.json')['rfl']);assert sum(k['n'] for k in h['log'])==H
 assert not h['commit'] or h['joint']>=.95
 assert h['encoded']==sum(k['y'] is not None for k in h['log'])
 return dict(w,closed=True,pre=True,sealed=True,hash=z['key'],encoded=h['encoded'],tie=posterior((6,0,0,0)),beta_tie=beta((6,0,6,0)))

def prepare(r):
 c=context(r);q=incumbent(c);v=roll(c,0,q,receipt=True);st=start(v,q,'rfl',blank(),read('linear.json')['rfl'])
 e=encode(v,v,q);ingest(st,0,e);d=choose(st,H)
 act=st['net']['support'];rep=st['net']['repair'];event=hazard(v)
 # choose an informative intervention at competitive estimated risk
 priority=-(d['adj']+(1-d['adj'])*act*rep) if event else d['risk']
 i=1+int(np.argmin(priority[1:])) if len(priority)>1 else 0;trial=st['qs'][i]
 qs=st['qs'];key0=digest([e,qs,trial]);a=roll(c,11,trial,receipt=True);u=roll(c,12,trial,receipt=True)
 def extract(z):
  obs=encode(v,z,trial);ff=divergence(z,[q])[0];obs['hit']=int(ff[0]>=0)
  extra=candidates(z,trial) if i and not z['y'][2] else {}
  z.pop('frames')
  return obs,ff,extra
 ans,ff,ext=extract(a);rep0,_,ext2=extract(u)
 return dict(r=r,b=q,v=v,qs=qs,pre=e,key=key0,trial=trial,i=i,first_pred=st['net']['prob'][i].tolist(),act=float(act[i]),repair=float(rep[i]),delta=st['net']['delta'][i].tolist(),event=event,first_div=ff,groups=st['di'],ans=ans,rep=rep0,post=a,otherpost=u,extra=ext,other=ext2,truth=dict(trim(a),at=localtime(a,event)),mapnum=initial(c)[0].map_id)
def strata(z):
 q=z['ans']['summary'];return (*q[:3],min(7,int(q[3]*8)),z['pre']['summary'][2],bool(np.any(z['ans']['seq'])),int(z['trial'][6]>=28))
def matching(data):
 ids={};nuis=[]
 for i,z in enumerate(data):
  ids.setdefault(strata(z),[]).append(i);e=np.array(z['pre']['seq'])
  a=np.array(z['ans']['seq']);motion=np.diff(a[:,:2],axis=0)
  # Matching on the public time course and visibility support, NOT on effect or future outcomes.
  nuis.append(np.r_[motion.ravel(),a[:,[8,11]].ravel(),a[:,5],a[:,12],z['pre']['summary'],e[:,[4,5,8,11,12,17]].mean(0),z['ans']['k']/256,z['ans']['summary'][3],np.array(z['ans']['seq'])[:,[4,5,17]].mean(0)])
 pairs=[]
 for ind in ids.values():
  edges=sorted((float(np.mean(np.abs(nuis[i]-nuis[j]))),i,j) for ii,i in enumerate(ind) for j in ind[ii+1:] if data[i]['mapnum']!=data[j]['mapnum'])
  used=set()
  for dist,i,j in edges:
   if i in used or j in used:continue
   used.update((i,j));pairs.append((i,j))
 return pairs


def decision(st):
 d=choose(st,H);n=st['net'];i=d['best'];k=int(n['pointer'][i].argmax())
 prob=n['prob'].copy();prob[:,2]=d['adj'];delta=prob[i]-prob[0]
 return dict(routing=d['routing'],switch=d['switch'],transition=transition(st,d,i),i=i,q=st['qs'][i],probs=prob[i].tolist(),diff=delta.tolist(),pred=int(np.sign(delta[2])) if abs(delta[2])>.05 else 0,episode=k,evidence=digest(st['M'][k]),risk=d['risk'].tolist(),change=n['change'][i].tolist())
def verify_once(st,c):
 # One equal 256-step budget slot. A direct deployment is also observed.
 # Only the first receipt treatment differs. No adaptation to independent scoring tapes.
 d=choose(st,H)
 offer=offers(st,d,H,'live')
 target=targeted(st,d)
 buy=bool(offer and offer['value'][2]>0)
 i=offer['candidate'] if buy else d['best']
 q=st['qs'][i];z=roll(c,13,q,receipt=True)
 prior=decision(st)
 obs=encode(st['v'],z,q);obs['hit']=int(divergence(z,[st['qs'][0]])[0][0]>=0)
 obs['local']=int(q[9]>=0 and divergence(z,[setedit(q,q[4:7])])[0][0]>=0)
 diag=diagnostic(st,i,z,obs);ingest(st,i,obs)
 if not obs.get('censored'):
  if buy and not z['y'][2]:st['ref']=d['best'];st['defend']=(d['best'],i)
  else:st['ref']=i
 after=decision(st)
 return dict(upstream=[[k,*a] for k,a in st['upstream'].items()],before=prior,proposal=offer,target=target,paid=buy,i=i,tape=13,diagnostic=diag,observed=obs,after=after)
def arms(z,wrong):
 out={};g=read('linear.json')['rfl']
 for name in VIEWS:
  if name=='wrong' and wrong is None:continue
  a={'full':z['ans'],'summary':hide(z['ans']),'sealed':None,'repeat':z['rep'],'wrong':None}[name]
  if name=='wrong':
   seq=np.array(z['ans']['seq']);seq[:,6:13]=np.array(wrong['seq'])[:,6:13];a=dict(z['ans'],seq=seq.tolist())
  st=init(z['v'],z['qs'],'rfl',blank(),g,z['groups']);ingest(st,0,z['pre']);st['ref']=z['i'];ingest(st,z['i'],a)
  common=decision(st)
  if a and a['seq'] is not None and not a['summary'][2]:extend(st,z['i'],(z['otherpost'],z['other']) if name=='repeat' else (z['post'],z['extra']))
  out[name]=dict(key=z['key'],charge=z['truth']['n'],visible=digest(a),common=common,free=decision(st),menu=st['qs'])
  out[name]['check']=verify_once(st,context(z['r']))
  out[name]['verified']=out[name]['check']['after']
 return out
def submit(x):
 z,donor=x;aa=arms(z,donor['ans'] if donor else None);v=z.pop('v')
 # Precommit a small discovery panel: first edit, capture area, fork, sprint, and composed alternatives
 z.pop('post');z.pop('otherpost')
 for f in ['extra','other']:z[f]=[q[7:] for q in z[f]]
 trial=z['trial'];qs=z['qs'];cand=[z['b'],trial]
 for pool0 in [[q for q in qs if q[6]<8 and q[6]>=0],[q for q in qs if 16<=q[6]<=18],[q for q in qs if q[6]>=28],[q for q in qs if q[6]>=28 and q[4:6]!=v['path'][-1]],aa['full']['menu'][len(qs):]]:
  cand+=next(([q] for q in pool0 if q not in cand),[])
 # sample dynamic alternatives by type, no future peeking
 for kind in (0,1,2,3):
  cand+=next(([q] for q in aa['full']['menu'][len(qs):] if (0 if q[-1]<8 else 1 if q[-1]<28 else 2 if q[-1]<40 else 3)==kind and q not in cand),[])
 cand+= [aa['full']['free']['q']]
 return dict(**z,entry=trim(v),branch=aa,donor=donor['r'] if donor else None,search=list(dict.fromkeys(cand)))
def merge_inquiry(history0,local):
 # Rebuild just the history visible at the next inquiry, from this arm's own outcomes.
 history0['context']=local['context']
 table={k:(.5*v,x) for k,(v,x) in history0['tab'].items()}
 for k,(v,x) in local['tab'].items():table[k]=(v+table.get(k,(0.,None))[0],x)
 history0['tab']=table
 for k,v in local['conditional'].items():
  history0['conditional'][k]=tuple(np.asarray(v)+np.asarray(history0['conditional'].get(k,(0,0,0.,0))))
def memory(r):
 cal=read('linear.json')['rfl'];m=blank();src=policy(context(r),'rfl',m,cal,2*H,1);rows=[]
 # challenge the actually recommended source route (including provisional ones), not a hindsight winner
 carry=src['opts'][src['held']];m['commit']=carry
 for j in (0,1):
  c=context(r,1,j);clear=blank();clear['commit']=carry
  a=policy(c,'rfl',copy.deepcopy(m),cal);b=policy(c,'rfl',clear,cal)
  assert a['opts'][a['old']]==b['opts'][b['old']];rows.append([a,b])
 # Extra branch: five subsequent stable encounters, then one shift.
 kept=copy.deepcopy(m);free=copy.deepcopy(m);series=[];nc=[];soft=copy.deepcopy(m);smooth=[]
 deploy=copy.deepcopy(m);ask=copy.deepcopy(m);factor=[]
 for e in range(2,8):
  c=context(r,e,int(e==7));clean=blank()
  clean['commit']=kept['commit']
  a=policy(c,'rfl',kept,cal,visits=7-e);b=policy(c,'rfl',clean,cal,visits=7-e,mode='soft')
  assert a['opts'][a['old']]==b['opts'][b['old']]
  soft['commit']=clean['commit'];soft['cert']=None
  u=policy(c,'rfl',soft,cal,visits=7-e,mode='soft')
  assert u['opts'][u['old']]==a['opts'][a['old']]
  smooth.append(u)
  deploy['commit']=clean['commit'];deploy['cert']=None
  da=policy(c,'rfl',deploy,cal,visits=7-e,mode='soft',ask_prior=blank())
  local=blank();local['commit']=clean['commit']
  ia=policy(c,'rfl',local,cal,visits=7-e,mode='soft',ask_prior=ask)
  merge_inquiry(ask,local)
  assert da['opts'][da['old']]==ia['opts'][ia['old']]==a['opts'][a['old']]
  factor.append([da,ia])
  series.append([a,b]);nc.append(policy(c,"rfl",free,cal,visits=7-e,mode="nocert"))
 return dict(r=r,source=src,br=rows+series,nocert=nc,soft=smooth,factor=factor)
def grade_mech(z):
 c=context(z['r']);b=tuple(z['b']);trial=tuple(z['trial']);plans={tuple(a[k]['q']) for a in z['branch'].values() for k in ('common','free','verified')};qs={b,trial,*plans}
 for a in z['branch'].values():
  for k in ('common','free','verified'):
   qs.add(tuple(a['menu'][a[k]['transition'][0]]))
   if a[k]['switch']:
    for ix in a[k]['switch'][:2]:qs.add(tuple(a['menu'][ix]))
 for q in plans:
  if q[9]>=0:qs.add(single_b(b,q))
 search=list(map(tuple,z['search']));ab=[[roll(c,t,q)['y'][2] for q in search] for t in range(721,729)]
 winner=search[np.argmax(np.sum(ab[:4],0))];qs.add(winner)
 panels=[]
 for t in range(701,705):
  o=roll(c,t,b,receipt=True);site=z['event'];row=[];by={q:roll(c,t,q,receipt=True) if q!=b else o for q in qs}
  def diff(v,u):return next((i for i,(a,b) in enumerate(zip(v['actions'],u['actions'])) if a!=b),-1)
  for q in sorted(qs):
   w=by[q];a=by.get(trial);u=by.get(single_b(b,q),o)
   row.append([q,dict(trim(w),at=localtime(w,site),vs0=diff(w,o),vsA=diff(w,a),vsB=diff(w,u),bypass=bool(site and min(site_dist(p,site[1:]) for p in w['path'])>3))])
  panels.append(row)
 return dict(r=z['r'],data=panels,ab=ab)
def grade_memory(z):
 out=[]
 for j,(a,b) in enumerate(z['br']):
  c=context(z['r'],max(1,j),int(j in (1,7)));opts=list(map(tuple,a['opts']));o=opts[a['old']]
  qs=list(dict.fromkeys([o,opts[0],opts[a['held']],tuple(b['opts'][b['held']]),*opts[1:4]]))
  if j>=2:
   no=z['nocert'][j-2];u=tuple(no['opts'][no['held']])
   if u not in qs:qs.append(u)
   soft=z['soft'][j-2];u=tuple(soft['opts'][soft['held']])
   if u not in qs:qs.append(u)
   for arm in z['factor'][j-2]:
    u=tuple(arm['opts'][arm['held']])
    if u not in qs:qs.append(u)
  out.append(dict(qs=qs,panels=[[[roll(c,t,q)['y'] for q in qs] for t in range(k,k+4)] for k in (801,811,821)]))
 # Each intervention is audited from its own identical predecision history.
 cf={key:[] for key in ('00','10','01','11')}
 g=read('linear.json')['rfl'];m=blank();policy(context(z['r']),'rfl',m,g,2*H,1)
 dep=copy.deepcopy(m);ask=copy.deepcopy(m)
 for j in range(2,7):
  c=context(z['r'],j)
  for key,b,working,prior in zip(cf,[z['br'][j][1],*z['factor'][j-2],z['soft'][j-2]],
        [blank(),dep,blank(),m],[None,blank(),ask,None]):
   working['commit']=tuple(b['src']);working['cert']=None;source=copy.deepcopy(working)
   live=policy(c,'rfl',working,g,visits=7-j,mode='soft',ask_prior=prior)
   assert digest(live['log'])==digest(b['log']) and live['held']==b['held']
   pick_skip(cf[key],c,source,g,live,7-j,'soft',prior)
   for l in live['log']:
    if l['k']=='probe':cf[key].append(pair(c,'rfl',source,g,live,l,7-j,'soft',prior))
   if key=='01':merge_inquiry(ask,working)
 return dict(r=z['r'],br=out,soft_cf=[u for u in cf['11'] if u['paid']],factor_cf=cf)
def all_stream(r):
 x=stream(r,read('linear.json'));x['arms'].append(flow(r,'fixed',None))
 for mode in ('single','off','nocert','ablate'):
  m=blank();g=read('linear.json')['rfl']
  x['arms'].append([policy(context(r,j,int(j>=4)),'ablate' if mode=='ablate' else 'rfl',m,g,visits=7-j,mode=mode) for j in range(8)])
 return x
def pick_skip(rows,c,source,g,live,visits,mode,prior=None):
 eligible=[l for l in live['log'] if l.get('decision') and l['k']=='deploy' and l['decision']['value'][2]<=0]
 if eligible:
  l=random.Random(seed(*c,'unelected')).choice(eligible)
  item=pair(c,'rfl',source,g,live,l,visits,mode,prior)
  item['eligible']=len(eligible);rows.append(item)
def grade_retrace(b,c):
 # Separate diagnostic tapes, after seal. Count *every* delayed-hazard proposal,
 # not just the ones the controller accepted. No transfer to primary success.
 out=[];o=incumbent(c);v=observed(c,0,o,256);event=hazard(v)
 for t,l in enumerate(b['log']):
  ev=l.get('diagnostic')
  if not ev or not ev['back']:continue
  k=ev['back'][0];q=tuple(b['opts'][k]);old=tuple(b['opts'][l['i']])
  a=setedit(o,q[4:7]);solo=single_b(o,q);rows=[]
  assert q[:7]==old[:7] and q!=old
  for tape in range(951,959):
   O,A,B,Q,I=[observed(c,tape,w,256) for w in (o,a,solo,q,old)]
   def div(u,v):return next((i for i,(x,y) in enumerate(zip(u['actions'],v['actions'])) if x!=y),-1)
   rows.append([[u['y'][2] for u in (O,A,B,Q,I)],localtime(O,event),localtime(A,event),A['n'],
     div(A,O),div(B,O),div(Q,A),div(Q,B)])
  out.append(dict(t=t,k=k,rows=rows))
 return out
def grade_stream(z):
 out=[];mode=[];m=blank();g=read('linear.json')['rfl'];cf=[];skipped=[];timing=[]
 for j in range(8):
  c=context(z['r'],j,int(j>=4));qs=[incumbent(c)]+[tuple(a[j]['opts'][a[j]['held']]) for a in z['arms']];d={q:[roll(c,t,q)['y'] for t in range(901,905)] for q in set(qs)}
  out.append([d[q] for q in qs]);mode.append(initial(c)[0].mode)
  b=z['arms'][0][j];timing.append(grade_retrace(b,c));source=copy.deepcopy(m)
  # This diagnostic fork is post-seal only; its outputs cannot enter the original state.
  def endpoint(snap,decision):
   st,hist,turn,_=snap
   last=hist[-1];ev=last.get('diagnostic')
   if not ev or not ev['back']:return
   k=ev['back'][0];i=last['i']
   t=len(hist)-1;entry=next(x for x in timing[-1] if x['t']==t)
   opts=[a for a,q in enumerate(st['qs']) if q[9]<0 and decision['risk'][a]<2]
   if not opts:return
   single=min(opts,key=lambda a:float(rate(decision['adj'][a],decision['dur'][a])))
   ids=[i,single,k,decision['best']]
   trajectories={}
   for a in dict.fromkeys(ids):
    trials=[]
    for n in range(4):
     z0=copy.deepcopy(snap)
     y=policy(c,'rfl',z0[0]['m'],g,visits=7-j,snap=z0,forced=a,offset=500000+5000*n,deploy_first=True)
     tail=y['log'][len(hist):]
     assert tail[0]['i']==a and tail[0]['k']=='deploy'
     held=roll(c,800000+n,y['opts'][y['held']])
     trials.append([[[x['n'],None if not x['y'] else x['y'][2],x['k']] for x in tail],held['y'][2]])
    trajectories[str(a)]=trials
   entry['remainder']=dict(left=H-st['steps'],ids=ids,pre=digest(hist),branches=trajectories)
  same=policy(c,'rfl',m,g,visits=7-j,observe=endpoint)
  assert digest(same['log'])==digest(b['log']) and same['held']==b['held']
  pick_skip(skipped,c,source,g,same,7-j,'live')
  for l in b['log']:
   if l['k']=='probe':cf.append(pair(c,'rfl',source,g,same,l,7-j,'live'))
 return dict(r=z['r'],data=out,pressure=mode,cf=cf,skip_cf=skipped,backgrade=timing)
