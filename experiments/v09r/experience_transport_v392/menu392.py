"""Use the very same learned partition and parent shrinkage. Add the feedback for actions the fact heads never nominated."""
from factlab392 import *
from factmodel392 import one_tree
from read392 import gz
NMS=('old','literal','expanded')
class Menu:
 def __init__(self,f,mode,late,early):self.f=f;self.mode=mode;self.late=late;self.early=early
 early_choice=FActor.early_choice
 def predict(self,x,g,orig):
  p=self.f.predict(x,g,orig);v,lf=self.late.predict(p['lx']);acts=np.tile(np.arange(4),(len(x),1))
  cmd=np.c_[orig,acts] if self.mode=='literal' else np.c_[p['cmd'],acts];how=v.argmax(1);return dict(**{s:w for s,w in p.items() if s not in ('cmd','late','choice','leaf')},cmd=cmd,late=cmd[np.arange(len(x)),how],choice=how,leaf=lf)
def tree_readout(prog,X,diff):
 nodes=copy.deepcopy(prog.nodes);X=X.astype('float32')
 def node(j,ix,prior):
  q=nodes[j];assert q['n']==len(ix);v=(diff[ix].sum(0)+8*prior)/(len(ix)+8);q['value']=v.tolist()
  if 'field' in q:
   keep=X[ix,q['field']]<=q['cut'];node(q['left'],ix[keep],v);node(q['right'],ix[~keep],v)
 node(0,np.arange(len(X)),np.zeros(diff.shape[1]));return Tree(nodes)
def train_menu(z,f):
 x=z['x'];n=len(x);fold=hashcode(z['ids'],3928553)%10;jury=np.flatnonzero((fold==6)|(fold==7));early=np.flatnonzero(fold>=8);Y=yscore(z['B'][:,None,None],z['bits'],z['g'][:,None,None]);m={'old':f};g=z['g'];inc=z['inc'];u=z['u']
 def pred(actor,ii):return actor.predict(x[ii].reshape(2*len(ii),-1),g[ii].repeat(2),inc[ii].reshape(-1))
 p=pred(f,jury);yy=Y[jury].reshape(-1,4);oldvals=np.take_along_axis(yy,p['cmd'],1);adv=np.c_[oldvals,yy]-oldvals[:,:1];full=tree_readout(f.late,p['lx'],adv)
 # Exact reconstruction of the old four outputs. Same evidence per origin, XOR of modes cannot be caused by a different late partition.
 for n0,n1 in zip(full.nodes,f.late.nodes):assert np.allclose(n0['value'][:4],n1['value'],atol=1e-13,rtol=0)
 for name in NMS[1:]:
  lat=full if name=='expanded' else Tree([{**q,'value':[q['value'][p] for p in (0,4,5,6,7)]} for q in full.nodes]);b=Menu(f,name,lat,f.early);pr=pred(b,early);cc=pr['late'].reshape(-1,2);yy=Y[early];ix=np.arange(len(early));uu=u[early];val=np.c_[yy[ix,uu,inc[early][ix,uu]],yy[ix,uu,cc[ix,uu]],yy[ix,1-uu,cc[ix,1-uu]]];b.early=one_tree(np.c_[x[early,0,:len(PRE_NAMES)],uu],val-val[:,:1],leaf=18);m[name]=b
 return m
def writegz(f,o):f.write(json.dumps(o,separators=(',',':'))+'\n')
def job(arg):
 i,c,r,w=arg;B.setup_cpu();torch.set_num_threads(1);fr=E/('fact_wire1' if w else 'fact1');src=E/('wire1' if w else 'run1');st=Study391(i,c,r);S=st.s;d=st.d;cut=js(fr/'start.json')['through_waves'];data,_=history(i,src,cut);p=policy_load(fr/str(i)/'before_any_new_task.pt');md={k:models(i,k) for k in K};M={k:train_menu(data[k],FActor(p[k])) for k in K};policy_save(d/'menus_before_trial.pt',{k+'/'+name:dict(late=M[k][name].late.nodes,early=M[k][name].early.nodes) for k in K for name in NMS});opt={};co=Counter();sc=defaultdict(Counter);op=defaultdict(Counter);compar=defaultdict(Counter);ex={}
 for ph in ('trial','blind'):
  for j in range(1 if w or ph=='trial' else 2):
   sites,P,up=S.public_sites(ph,j);dd=d/f'{j:03}_{ph}';prefix={};native={};co.update({ph+'/up_'+a:int(v) for a,v in up.items()})
   with gzip.open(dd/'physical.jsonl.gz','xt',encoding='utf8',compresslevel=1) as ff,gzip.open(dd/'uninterrupted.jsonl.gz','xt',encoding='utf8',compresslevel=1) as wf:
    for k in K:
     z=sites[k];ab,_,pre=st.candidates(k,z);ids=z['ids'];g=z['g'];n=len(g);ix=np.arange(n);role,u=orient(ids,pre,*md[k],i);mm=M[k];ep={name:m.early_choice(pre[:,0],u)[:2] for name,m in mm.items()};rng=np.random.default_rng(39233513+i*32791+int(k=='T')*73+int(ph=='trial')*911+j*133);audit=np.sort(rng.choice(n,(n+9)//10,replace=False));who=rng.integers(3,size=len(audit));npz(dd/(k+'_before_first.npz'),ids=ids,ab=ab,ky=z['ky'],g=g,u=u,role=role,**{s:np.array(q).T for s,q in ep.items()},audit=audit,who=who)
     stream={}
     for h,tag in zip(audit,who):
      name=NMS[tag];obs=real_session(st,k,int(h),z,pre[h],int(u[h]),int(role[h]),ab[h],int(g[h]),mm[name],md[k]);stream[int(h)]=name,obs;writegz(wf,dict(k=k,h=int(h),name=name,**obs));co[ph+'/sessions']+=1;co[ph+'/session_steps']+=obs['steps']
     O=np.zeros((n,2,len(LIVE_NAMES)),np.float32);reach=np.zeros((n,2),bool);nom=np.full((n,2),-1,int)
     for h in range(n):
      for b0 in (0,1):
       key=tuple(map(int,z['ky'][h]))+(int(ab[h,b0]),)
       if key not in prefix:
        ob,sub,xe=S.open_prefix(key[0],key[1:]);prefix[key]=ob,sub,xe;writegz(ff,['prefix',key,ob,sub,xe]);co[ph+'/prefix_steps']+=len(sub)
       ob,sub,xe=prefix[key];assert ob[:4]==z['O'][h] and sub[:3]==z['Q'][h] and xe[:3]==z['A'][h]
       if len(ob)==5:reach[h,b0]=True;nom[h,b0]=ob[-1][9];O[h,b0]=livefeatures(ob[3],ob[4],sub[3],xe[3])
     views=[extract(pre,O,reach,nom,role,np.full(n,b0,int),*md[k]) for b0 in (0,1)];X=np.stack([a for a,inc in views],1);inc=np.maximum(0,np.stack([inc for a,inc in views],1));act={'own':(u,inc[ix,u]),'base':(np.zeros(n,int),np.maximum(nom[:,0],0))};opts={}
     for name,model in mm.items():
      pr=model.predict(X.reshape(n*2,-1),g.repeat(2),inc.reshape(-1));late=pr['late'].reshape(n,2);opts[name]=pr['cmd'].reshape(n,2,-1);ch,slot=ep[name];act[name+'_late']=(u,late[ix,u]);act[name+'_whole']=(slot,np.where(ch==0,inc[ix,slot],late[ix,slot]))
     if ph=='blind':
      for mode in ('late','whole'):act['chosen_'+mode]=act[opt[k+'/'+mode]+'_'+mode]
     npz(dd/(k+'_before_terminal.npz'),reach=reach,nom=nom,inc=inc,old_menu=opts['old'],**{a:np.c_[s,v] for a,(s,v) in act.items()})
     bits=np.empty((n,2,4),int)
     for h in range(n):
      for p0 in (0,1):
       pref=tuple(map(int,z['ky'][h]))+(int(ab[h,p0]),);ob,sub,xe=prefix[pref]
       for a in range(4):
        key=pref+(-1 if not reach[h,p0] or a==nom[h,p0] else a,)
        if key not in native:
         b0,tr,rc=S.factorial_route(key[0],key[1:]);assert [q[0]+[q[1]] for q in tr[:4]]==ob[:4] and [v[1] for v in rc[:4]]==sub and [v[2] for v in rc[:4]]==xe
         if reach[h,p0]:assert tr[4][0]+[tr[4][1]]==ob[4] and rc[4][1]==a
         native[key]=bz=int(b0);writegz(ff,['terminal',key,bz,tr,rc]);co[ph+'/routes']+=1;co[ph+'/steps']+=len(tr)
        bits[h,p0,a]=native[key]
     B0=bits[ix,0,np.maximum(nom[:,0],0)];Y=yscore(B0[:,None,None],bits,g[:,None,None]);vy={name:Y[ix,s,a] for name,(s,a) in act.items()};yo=vy['own'];npz(dd/(k+'_outcomes.npz'),bits=bits,B=B0,**vy)
     for h,(name,ob) in stream.items():
      s,aa=act[name+'_whole'];assert s[h]==ob['first'] and (not reach[h,s[h]] or aa[h]==ob['request4']) and bits[h,s[h],aa[h]]==ob['end']
     for name,v in vy.items():
      q=sc[ph+'/'+k+'/'+name];delta=v-yo;q.update(n=n,net=int(v.sum()),safe=int((v>0).sum()),lost=int((v<0).sum()),relative=int(delta.sum()),help=int((delta>0).sum()),hurt=int((delta<0).sum()))
     for mode in ('late','whole'):
      old=vy['old_'+mode];new=vy['expanded_'+mode]
      if ph=='trial':opt[k+'/'+mode]='expanded' if new.sum()>old.sum() else 'old'
      else:
       delta=new-old;c0=compar[k+'/'+mode];c0.update(n=n,better=int((delta>0).sum()),worse=int((delta<0).sum()),net=int(delta.sum()))
     if ph=='blind':
      oldcmd=opts['old'][ix,u];mx=Y[ix,u].max(1);maxoff=np.take_along_axis(Y[ix,u],oldcmd,1).max(1);sa=act['expanded_late'][1];nov=(oldcmd!=sa[:,None]).all(1);opp=(mx>yo)&reach[ix,u];blocked=opp&(maxoff<=yo);release=vy['expanded_late']>yo;dx=vy['expanded_late']-vy['old_late'];q=op[k]
      for name,mask in [('all',reach[ix,u]),('old_could_not_help',blocked),('old_could_help',opp&~blocked),('no_gain_available',~opp&reach[ix,u])]:
       zc=op[k+'/'+name];zc.update(n=int(mask.sum()),novel_action=int((mask&nov).sum()),novel_help=int((mask&nov&(dx>0)).sum()),novel_hurt=int((mask&nov&(dx<0)).sum()),help_vs_own=int((mask&release).sum()),net_vs_old=int(dx[mask].sum()))
      for label,mask in [('rescued',blocked&nov&release),('hurt',nov&(dx<0))]:
       if mask.any() and k+'/'+label not in ex:
        h=int(np.flatnonzero(mask)[0]);ex[k+'/'+label]=dict(i=i,panel=j,root=int(ids[h]),goal=int(g[h]),base=int(B0[h]),menu=oldcmd[h].tolist(),natural_first=int(u[h]),literal=int(sa[h]),original_late=int(act['old_late'][1][h]),inc=int(inc[h,u[h]]),ends=bits[h,u[h]].tolist())
   S.free(P)
  if ph=='trial':put(d/'selection_before_blind.json',opt)
 out=dict(i=i,counts=co,policies=sc,comparison=compar,opportunity=op,examples=ex,choices=opt);put(d/'summary.json',out);return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;src=E/('wire1' if w else 'run1');c=js(src/'start.json')['cfg'];c.update(phases=dict(practice=90,trial=84 if w else 600,blind=84 if w else 600),starts=dict(practice=1921000000,trial=1967000000 if w else 1937000000,blind=1973000000 if w else 1943000000));r=E/('menu_wire1' if w else 'menu1');r.mkdir();put(r/'start.json',dict(cfg=c,pins={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (Path(__file__),E/'MENU_MODEL.md')}));t=time.monotonic();ok=False
 try:
  counts=Counter();D={s:defaultdict(Counter) for s in ('policies','comparison','opportunity')};ex={};sel=Counter()
  with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as p:
   for q in p.map(job,[(i,c,r,w) for i in c['sources']]):
    counts.update(q['counts']);ex.update(q['examples']);sel.update(k+'/'+v for k,v in q['choices'].items())
    for tag in D:
     for nm,v in q[tag].items():D[tag][nm].update(v)
  put(r/'summary.json',dict(counts=counts,**D,examples=ex,choices=sel));ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-t))
if __name__=='__main__':main()
