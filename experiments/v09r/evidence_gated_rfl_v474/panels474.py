from calibrate474 import *
import copy
VIEWS=['full','summary','sealed','wrong','repeat']
def wire(r):
 c=context(r);b=base(c);v=roll(c,0,b,receipt=True,detail=True);w=make(c,0);o=w.observe();head=0;stuck=False
 for t,(a,j) in enumerate(zip(v['actions'],v['spatial'])):
  xy=o.hero;req,tags,params=N.grid_state(o,head,xy,stuck,t);assert a==(N.grid_edit(b[0],params,req) if tags[0] else req)
  assert [tuple(i) for i in j[26]]==[(int(x)-10,int(y)-10) for y,x in np.argwhere(o.image[2])]
  o,f=w.step(a);assert tuple(j[2:4])==o.hero and j[23]==f.buff_pickup and j[24]==round(50*o.scalar[4]);stuck=xy==o.hero;head=(a+2)%8 if stuck else a%8
 assert w.done
 z=prepare(r);a=arms(z,z['rep']);u=arms(z,z['ans']);assert a['sealed']==u['sealed'] and all(l['key']==z['key'] for l in a.values())
 m=blank();m['commit']=tuple(z['qs'][2]);h=policy(c,'rfl',m,read('cal.json')['rfl']);assert sum(k['n'] for k in h['log'])==H
 assert not h['commit'] or h['post'][0]>=.95
 return dict(r=r,frames=v['n'],closed=True,pre=True,sealed=True,hash=z['key'],tie=posterior((6,0,0,0)))
def prepare(r):
 c=context(r);b=base(c);v=roll(c,0,b,receipt=True);a=roll(c,11,TRIAL,receipt=True);u=roll(c,12,TRIAL,receipt=True)
 qs=common(c,v);pre=encode(v);ans=encode(a);rep=encode(u);key0=digest([pre,qs,TRIAL])
 return dict(r=r,b=b,v=v,pre=pre,qs=qs,key=key0,ans=ans,rep=rep,truth=trim(a),mapnum=make(c,0).map_id)
def strata(z):
 q=z['ans']['summary'];return (*q[:3],min(7,int(q[3]*8)),z['b'][0])
def matching(data):
 ids={};nuis=[]
 for i,z in enumerate(data):
  ids.setdefault(strata(z),[]).append(i);e=np.array(z['pre']['seq']);nuis.append(np.r_[z['pre']['summary'],e[:,[4,5,8,11,21]].mean(0)])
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
 # Difference against the common, already submitted local edit. Same comparison in every branch.
 j=1;prob=n['prob'].astype(float);prob[:,2]=d['adj'];delta=prob[i]-prob[j]
 direction=float(delta[2]);a=st['receipt'];seq=a['seq'] if a and 'seq' in a else st['e']['seq']
 return dict(i=i,q=st['qs'][i],runner=st['qs'][other],probs=prob[i].tolist(),diff=delta.tolist(),pred=int(np.sign(direction)) if abs(direction)>.05 else 0,segment=k,evidence=seq[k],p_local=prob[1].tolist(),risk=d['risk'].tolist())
def arms(z,wrong):
 out={};g=read('cal.json')['rfl']
 for name in VIEWS:
  if name=='wrong' and wrong is None:continue
  a={'full':z['ans'],'summary':dict(summary=z['ans']['summary']),'sealed':None,'repeat':z['rep'],'wrong':dict(summary=z['ans']['summary'],seq=wrong['seq']) if wrong else None}[name]
  st=init_state(z['v'],list(z['qs']),'rfl',blank(),g);update_net(st,a,False);common_action=decision(st);update_net(st,a,True);choice=decision(st)
  out[name]=dict(key=z['key'],charge=z['truth']['n'],common=common_action,free=choice,menu=st['qs'])
 return out
def submit(x):
 z,donor=x;aa=arms(z,donor['ans'] if donor else None);v=z.pop('v')
 return dict(**z,entry=trim(v),branch=aa,donor=donor['r'] if donor else None)
def mechanism():
 z=pool(prepare,roots('mechanism'));mat=matching(z);other={i:j for a,b in mat for i,j in [(a,b),(b,a)]}
 return pool(submit,[(v,z[other[i]] if i in other else None) for i,v in enumerate(z)])
def stream(r):
 out=[];cal=read('cal.json')
 for role in ROLES:
  m=blank();out.append([policy(context(r,j,int(j>=4)),role,m,cal[role]) for j in range(8)])
 return dict(r=r,arms=out)
def memory(r):
 # A pre-existing competent branch is challenged on the source episode, not selected by its hidden outcome.
 cal=read('cal.json')['rfl'];m=blank();m['commit']=(2,0,0,(28,30,23)[seed(r,'reference')%3]);src=policy(context(r),'rfl',m,cal,2*H);rows=[]
 for j in (0,1):
  c=context(r,1,j);a=policy(c,'rfl',copy.deepcopy(m),cal);b=policy(c,'rfl',blank(),cal);rows.append([a,b])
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
 return dict(r=z['r'],data=panels)
def grade_memory(z):
 out=[]
 for j,(a,b) in enumerate(z['br']):
  c=context(z['r'],1,j);opts=list(map(tuple,a['opts']));o=opts[a['old']];qs=list(dict.fromkeys([q for q in opts if q[0]==o[0]]+[opts[a['held']],tuple(b['opts'][b['held']])]))
  out.append(dict(qs=qs,panels=[[[roll(c,t,q)['y'] for q in qs] for t in range(k,k+4)] for k in (801,811)]))
 return dict(r=z['r'],br=out)
def grade_stream(z):
 out=[]
 for j in range(8):
  c=context(z['r'],j,int(j>=4));qs=[base(c)]+[tuple(a[j]['opts'][a[j]['held']]) for a in z['arms']];d={q:[roll(c,t,q)['y'] for t in range(901,905)] for q in set(qs)}
  out.append([d[q] for q in qs])
 return dict(r=z['r'],data=out)

