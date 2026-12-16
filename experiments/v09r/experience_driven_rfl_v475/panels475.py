from calibrate475 import *
import copy
VIEWS=['full','summary','sealed','wrong','repeat']
def wire(r):
 w=parity(r);z=prepare(r);a=arms(z,z['rep']);u=arms(z,z['ans']);assert a['sealed']==u['sealed'] and all(l['key']==z['key'] for l in a.values())
 m=blank();m['commit']=tuple(z['qs'][2]);h=policy(context(r),'rfl',m,read('cal.json')['rfl']);assert sum(k['n'] for k in h['log'])==H
 assert not h['commit'] or h['post'][0]>=.95
 assert h['encoded']==sum(k['y'] is not None for k in h['log'])
 return dict(w,closed=True,pre=True,sealed=True,hash=z['key'],encoded=h['encoded'],tie=posterior((6,0,0,0)),beta_tie=beta((6,0,6,0)))
def prepare(r):
 c=context(r);b=base(c);v=roll(c,0,b,receipt=True);a=roll(c,11,TRIAL,receipt=True);u=roll(c,12,TRIAL,receipt=True)
 qs=common(c,v);pre=encode(v,v,b);ans=encode(v,a,TRIAL);rep=encode(v,u,TRIAL);key0=digest([pre,qs,TRIAL])
 return dict(r=r,b=b,v=v,pre=pre,qs=qs,key=key0,ans=ans,rep=rep,truth=trim(a),mapnum=make(c,0).map_id)
def strata(z):
 q=z['ans']['summary'];return (*q[:3],min(7,int(q[3]*8)),z['b'][0],bool(np.any(z['ans']['seq'])))
def matching(data):
 ids={};nuis=[]
 for i,z in enumerate(data):
  ids.setdefault(strata(z),[]).append(i);e=np.array(z['pre']['seq']);nuis.append(np.r_[z['pre']['summary'],e[:,[4,5,8,11,12,17]].mean(0),z['ans']['k']/256,z['ans']['summary'][3]])
 pairs=[]
 for ind in ids.values():
  edges=sorted((float(np.mean(np.abs(nuis[i]-nuis[j]))),i,j) for ii,i in enumerate(ind) for j in ind[ii+1:] if data[i]['mapnum']!=data[j]['mapnum'])
  used=set()
  for dist,i,j in edges:
   if i in used or j in used:continue
   used.update((i,j));pairs.append((i,j))
 return pairs

def decision(st):
 d=choose(st,H);n=st['net'];i=d['best'];other=next(k for k in np.argsort(d['risk']) if k!=i);k=int(n['pointer'][i].argmax())
 prob=n['prob'].copy();prob[:,2]=d['adj'];delta=prob[i]-prob[1]
 return dict(i=i,q=st['qs'][i],runner=st['qs'][other],probs=prob[i].tolist(),diff=delta.tolist(),pred=int(np.sign(delta[2])) if abs(delta[2])>.05 else 0,episode=k,evidence=digest(st['M'][k]),p_local=prob[1].tolist(),risk=d['risk'].tolist(),change=n['change'].tolist(),events=prob.tolist(),ab=float(prob[2,2]-prob[3,2]))
def arms(z,wrong):
 out={};g=read('cal.json')['rfl']
 for name in VIEWS:
  if name=='wrong' and wrong is None:continue
  a={'full':z['ans'],'summary':hide(z['ans']),'sealed':None,'repeat':z['rep'],'wrong':dict(z['ans'],seq=wrong['seq']) if wrong else None}[name]
  st=init(z['v'],z['qs'],'rfl',blank(),g);ingest(st,0,z['pre'],False);st['ref']=1;ingest(st,1,a,False)
  common_action=decision(st);extend(st,a);choice=decision(st)
  out[name]=dict(key=z['key'],charge=z['truth']['n'],visible=digest(a),common=common_action,free=choice,menu=st['qs'])
 return out
def submit(x):
 z,donor=x;aa=arms(z,donor['ans'] if donor else None);v=z.pop('v')
 return dict(**z,entry=trim(v),branch=aa,donor=donor['r'] if donor else None)

def memory(r):
 cal=read('cal.json')['rfl'];m=blank();m['commit']=(2,0,0,(28,30,31)[seed(r,'reference')%3]);src=policy(context(r),'rfl',m,cal,2*H,1);rows=[]
 for j in (0,1):
  c=context(r,1,j);clear=blank();clear['commit']=m['commit']
  a=policy(c,'rfl',copy.deepcopy(m),cal);b=policy(c,'rfl',clear,cal)
  assert a['opts'][a['old']]==b['opts'][b['old']];rows.append([a,b])
 return dict(r=r,source=src,br=rows)
def grade_mech(z):
 c=context(z['r']);b=base(c);plans={tuple(a[k]['q']) for a in z['branch'].values() for k in ('common','free')};qs={TRIAL,b,*plans}
 for q in plans:
  if q[1]>=0:qs.add((b[0],*q[1:]))
 panels=[]
 for t in range(701,705):
  o=roll(c,t,b);site=o['ev'][0];row=[]
  for q in sorted(qs):
   w=o if q==b else roll(c,t,q);row.append([q,dict(trim(w),bypass=site is not None and site not in w['path'])])
  panels.append(row)
 ab=[[roll(c,t,q)['y'][2] for q in z['qs']] for t in range(721,729)]
 return dict(r=z['r'],data=panels,ab=ab)
def grade_memory(z):
 out=[]
 for j,(a,b) in enumerate(z['br']):
  c=context(z['r'],1,j);opts=list(map(tuple,a['opts']));o=opts[a['old']];qs=list(dict.fromkeys([q for q in opts if q[0]==o[0]]+[opts[a['held']],tuple(b['opts'][b['held']])]))
  out.append(dict(qs=qs,panels=[[[roll(c,t,q)['y'] for q in qs] for t in range(k,k+4)] for k in (801,811,821)]))
 return dict(r=z['r'],br=out)
def grade_stream(z):
 out=[]
 for j in range(8):
  c=context(z['r'],j,int(j>=4));qs=[base(c)]+[tuple(a[j]['opts'][a[j]['held']]) for a in z['arms']];d={q:[roll(c,t,q)['y'] for t in range(901,905)] for q in set(qs)}
  out.append([d[q] for q in qs])
 return dict(r=z['r'],data=out)
