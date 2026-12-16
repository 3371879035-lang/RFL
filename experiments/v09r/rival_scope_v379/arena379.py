from pathlib import Path
import sys,os,json,gzip
for e in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[e]='1'
E=Path(__file__).resolve().parent;P8=E.parent/'selection_feedback_v378';sys.path.insert(0,str(P8))
import run378 as old
from run378 import prev,np,B,M,rd,read,save,dump,utc,K,public,Counter,m
from learner379 import *
C=read(E/'contract.json')
STATE_NAMES=['goal_timely','early_request','parent_acts','history_conflict','log_history_count','base_p_gain','base_p_loss','parent_cal_p_gain','parent_cal_p_loss']+['favorite_is_'+str(j) for j in range(4)]+['t1_field_'+str(j) for j in range(1,8)]+['t2_field_'+str(j) for j in range(1,8)]+['t2_delta_'+str(j) for j in range(1,8)]+['t2_flag0','t2_flag1']+['t2_nominal_is_'+str(j) for j in range(4)]
RIVAL_NAMES=STATE_NAMES+['second_rival']+['rival_is_'+str(j) for j in range(4)]+['rival_p_gain','rival_p_loss','rival_p_now','rival_p_later','prior_net_vs_parent','prior_goal_vs_parent','prior_other_vs_parent']
def utility(z0,z,g):return np.where((z0&~z)!=0,-1,((~z0&z&g)!=0).astype(int))
def consequences(z0,zp,zr,g):
    get=lambda z,mask:((z&mask)!=0).astype(int)
    return np.c_[utility(z0,zr,g)-utility(z0,zp,g),get(zr,g)-get(zp,g),get(zr,3^g)-get(zp,3^g)]
def write_pred(out,key,p):
    for nm in ('direct','failed','not_failed','mix','alpha','joined','failed_leaf','not_failed_leaf','direct_leaf'):out[key+nm]=p[nm]
def make(x,early,g,h1,ob,amb,hh,pb,theta,live):
    n=len(x);ii=np.arange(n);nom=ob[:,9];s=pb@m.LUT;val=s[:,:,2]-s[:,:,0];val[ii,nom]=-np.inf;order=np.argsort(-val,axis=1,kind='stable');b=order[:,0]+1;r=order[:,1:3]+1
    fb,log=old.features(pb,b,nom,g);raw=s[ii,b-1];cal=old.calibrate(fb,log,theta) if live else raw
    parent=b*(cal[:,2]>cal[:,0]);z1=prev.frame(h1);z2=prev.frame(ob);ct=np.c_[g==1,early,parent!=0,amb,hh,raw[:,2],raw[:,0],cal[:,2],cal[:,0],np.eye(4)[b-1],h1[:,1:8],ob[:,1:8],ob[:,1:8]-h1[:,1:8],z2[:,7:9],np.eye(4)[nom]]
    vec=pb@np.c_[m.U,m.DELTA].astype('f');bvec=vec[ii,b-1].copy();bvec[:,0]=cal[:,2]-cal[:,0];bvec*=((parent!=0)[:,None])
    pred=vec[ii[:,None],r-1]-bvec[:,None,:];features=[]
    for rank in range(2):
        a=r[:,rank]-1;idx=pb[ii,a];ss=s[ii,a];features.append(np.c_[ct,np.full(n,rank),np.eye(4)[a],ss[:,2],ss[:,0],idx[:,1:10].sum(1),idx[:,10:].sum(1),pred[:,rank]])
    xp=np.stack(features,axis=1);assert xp.shape[2]==len(RIVAL_NAMES) and ct.shape[1]==len(STATE_NAMES)
    return dict(b=b,r=r,parent=parent,ct=ct,x=xp,basis=pred,obs=ob)
class Study(old.Study):
    def __init__(self,i,cfg,root):
        super().__init__(i,cfg,root);fr=P8/'run1'/str(i);self.parent_fit=rd(fr/'frozen.npz');self.parent_live=read(fr/'adopt.json');self.learner={(k,a):Evidence() for k in K for a in AR};self.mod379={k:Moderator() for k in K};self.before_life={};self.ok379={}
    def call(self,P,ix,l,e,a,ep,obs):
        if ep is None:ep=self.reach(P,ix[l],e)
        pp=ep.public();assert [*pp[0],pp[1]]==obs
        ep.when=2;ep.move=a-1 if a else None;end=ep.finish();tr=B.p.compact(end);assert tr[2][0]+[tr[2][1]]==obs
        return int(end.result),[v[2] for v in tr],tr[:2]
    def snap(self):
        save(self.d/'frozen.json',dict(models={k+'_'+a:dict(beta=net.beta.tolist(),trees={e:tr.nodes for e,tr in net.trees.items()}) for (k,a),net in self.learner.items()},moderators={k:dict(avg=mo.avg,tree=mo.tree.nodes) for k,mo in self.mod379.items()},state_names=STATE_NAMES,rival_names=RIVAL_NAMES))
    def block(self,ph,w):
        phase=ph in ('life','test');d=self.d/f'{w:03}_{ph}';d.mkdir();cfg=self.cfg
        with open(os.devnull,'w') as null:self.f=null;P=self.frame(ph,w);h=self.early_inputs(P,w,ph,d)
        ix=h['ix'];pub=public(P,ix);n=len(ix);ii=np.arange(n);g=h['goal'];rng=h['rng'];perm=rng.permutation(n);uni=rng.random(n);coin=rng.random(n);assigned=rng.integers(2,size=n);N=min(n,cfg['tickets'])
        early={};core={};kg={};spec={};haps={};out=dict(perm=perm,uniform=uni,coin=coin,rank_draw=assigned,paid_notice=h['notice']);keys=set()
        for k in K:
            xx=h['x'][k];early[k]=h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0);kk=np.array([self.bk[k].get(prev.sig(x,z,o),np.zeros(3,int)) for x,z,o in zip(xx,g,pub['offer'])]);amb=(kk[:,0]>0)&(kk[:,2]>0);count=np.log1p(kk.sum(1));haps[k]=(amb,count)
            core[k]=np.c_[xx,early[k],np.eye(4)[pub['offer']],prev.frame(pub['arr']),amb,count];kg[k]=[(int(l),int(e)) for l,e in enumerate(early[k])];keys.update(kg[k]);out[k+'_early']=early[k];out[k+'_core']=core[k]
        dump(d/'early.npz',out)
        keys=sorted(keys);eps={};obs={}
        for l,e in keys:
            ep=self.reach(P,ix[l],e);ob=ep.public();eps[l,e]=ep;obs[l,e]=[*ob[0],ob[1]]
        issued={};pred={};commands={};ticket={};ticketdump={}
        for k in K:
            ob=np.array([obs[key] for key in kg[k]]);x=prev.design(core[k],prev.frame(ob),early[k],g);pb=self.pb(k,x)
            H=make(x,early[k],g,pub['arr'],ob,*haps[k],pb,self.parent_fit[k+'_matched'],self.parent_live[k+'_matched']);spec[k]=H
            mod=self.mod379[k];pF,idx=mod.predict(H['ct']);H['pF']=pF
            for nm in ('b','r','parent','x','basis','ct','obs','pF'):issued[k+'_'+nm]=H[nm]
            issued[k+'_pF_leaf']=idx;cmd={'parent':H['parent'],'keep':np.zeros(n,int),'favorite':H['b'],'rank2':H['r'][:,0],'rank3':H['r'][:,1]}
            for ar in AR:
                net=self.learner[k,ar];key=k+'_'+ar+'_';p=net.predict(H['x'],H['basis'],pF);pred[k,ar]=p;write_pred(issued,key,p)
                for nm in ('joined','direct','mix'):cmd[ar+'_'+nm]=decide(p[nm],H['r'],H['parent'])
                if ph=='blind':cmd[ar]=cmd[ar+'_joined'] if self.ok379[k,ar] else H['parent']
                if ph=='test':
                    t=trial_tickets(p,perm,coin,uni,N,ar=='failure_duel');ticket[k,ar]=t
                    if ar=='failure_duel':
                        alt=net.predict(H['x'],H['basis'],pF,self.before_life[k]);sh=trial_tickets(alt,perm,coin,uni,N,True)
                        issued[key+'without_latest_life_site']=sh[0];issued[key+'without_latest_life_rank']=sh[1];issued[key+'without_latest_life_joined']=decide(alt['joined'],H['r'],H['parent'])
            for name,ca in cmd.items():issued[k+'_cmd_'+name]=ca
            commands[k]=cmd
        dump(d/'issued.npz',issued)
        def put_tickets():
            for (k,ar),t in ticket.items():
                for nm,vv in zip(('site','rank','prob','block'),t):ticketdump[k+'_'+ar+'_'+nm]=vv
            dump(d/'tickets.npz',ticketdump)
        if ph=='test':put_tickets()
        parent_menu={key:set() for key in keys}
        for k,H in spec.items():
            for l,key in enumerate(kg[k]):parent_menu[key].update([int(H['parent'][l])] if phase else range(5))
        anc={};treat={};pre={};physical=Counter(opened=len(P['ids']),eligible=n,early_reads=h['reads'])
        def open_routes(f,bank,menu,kind):
            for key,acts in sorted(menu.items()):
                l,e=key;nom=obs[key][9]
                for a in sorted(acts):
                    if a==nom+1:continue
                    z,path,prefix=self.call(P,ix,l,e,a,eps.pop(key,None),obs[key])
                    if key in pre:assert pre[key]==prefix
                    else:pre[key]=prefix
                    if kind=='paid' and (l,e,a) in anc:assert anc[l,e,a]==(z,path)
                    bank[l,e,a]=(z,path);f.write(json.dumps([kind,l,e,a,z,path],separators=(',',':'))+'\n')
                    physical.update({kind+'_routes':1,kind+'_steps':len(path)})
        with gzip.open(d/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            open_routes(f,anc,parent_menu,'factual' if phase else 'audit');factual={}
            for k,H in spec.items():
                factual[k]=np.array([anc[(*key,int(a))][0] for key,a in zip(kg[k],H['parent'])],int)
            dump(d/'parent_outcomes.npz',factual)
            if ph=='life':
                for k,H in spec.items():
                    fail=(factual[k]&g)==0;nf=int(fail.sum());take=min(N,nf)
                    for ar in AR:
                        sel=perm[:take] if ar=='ordinary' else perm[fail[perm]][:take];pop=n if ar=='ordinary' else nf;pr=(take/(2*pop)) if take else 1.
                        ticket[k,ar]=(sel,assigned[sel],np.full(take,pr),np.full(take,pop,int))
                put_tickets()
            if phase:
                menus={}
                for (k,ar),(sel,rank,pr,lens) in ticket.items():
                    H=spec[k]
                    for l,j in zip(sel,rank):
                        key=kg[k][l];menus.setdefault(key,set()).update((0,int(H['b'][l]),int(H['r'][l,j])))
                open_routes(f,treat,menus,'paid')
        scores={};recs={}
        for k,H in spec.items():
            parent=H['parent'];b=H['b'];r=H['r'];zP=factual[k];fail=(zP&g)==0
            if phase:
                for ar in AR:
                    net=self.learner[k,ar];sel,rk,pr,_=ticket[k,ar];r0=r[sel,rk];key0=[kg[k][l] for l in sel]
                    z0=np.array([treat[(*key,0)][0] for key in key0],int);zb=np.array([treat[(*key,int(a))][0] for key,a in zip(key0,b[sel])],int);zr=np.array([treat[(*key,int(a))][0] for key,a in zip(key0,r0)],int);assert np.array_equal(np.where(parent[sel]==0,z0,zb),zP[sel])
                    y=consequences(z0,zP[sel],zr,g[sel]);key=k+'_'+ar+'_';recs[key+'results']=np.c_[z0,zb,zr];recs[key+'target']=y
                    weight=1/(2*pr);net.add(H['x'][sel,rk],y,H['basis'][sel,rk],fail[sel],weight,ph=='test' or ar=='ordinary')
                    if ph=='test':net.learn_gate(pred[k,ar],H['pF'],sel,rk,y,weight)
                    if ph=='life' and ar=='failure_duel':self.before_life[k]=net.old()
                    net.refit()
                self.mod379[k].add(H['ct'],fail);self.mod379[k].fit()
            else:
                zs=np.empty((n,5),int)
                for l,key in enumerate(kg[k]):
                    nom=obs[key][9]
                    for a in range(5):zs[l,a]=anc[(*key,0 if a==nom+1 else a)][0]
                recs[k+'_menu']=zs;scores[k]={nm:int(utility(zs[:,0],zs[ii,ca],g).sum()) for nm,ca in commands[k].items()}
        dump(d/'observed.npz',recs)
        ff=P['f'];at={int(o):j for j,o in enumerate(ff['at'])};inc=set(ix);tail=[];more=0
        for pos,root in enumerate(P['ids']):
            j=at.get(pos)
            if j in inc:continue
            if j is None:
                t=ff['ts'][pos];key=None if t<0 else B.path_key(t,ff['s0'][pos] if t==0 else ff['s1'][pos])
            else:key=(1,int(P['a'][j])) if P['orig'][j] else None
            ep=ff['ep'][pos] if key is None else B.p.Port(*self.native_args(root),when=key[0],move=key[1]);end=ep.finish();tail.append([root,int(end.result),len(B.p.compact(end))]);more+=int(key is not None)
        dump(d/'tail.npz',dict(root_z_steps=np.asarray(tail,int).reshape(-1,3)));tailsteps=sum(v0[2] for v0 in tail);pref=n+more
        physical.update(tail_routes=len(tail),tail_steps=tailsteps,prefix_overhead=pref,steps=physical['factual_steps']+physical['paid_steps']+physical['audit_steps']+tailsteps+pref)
        self.free(P);save(d/'done.json',dict(physical=physical,scores=scores));return physical,scores
    def wave(self,w):
        c,_=self.block('life',w);v,_=self.block('test',w);c.update(v);return c
    def assess(self):
        self.snap();tr,sc=self.block('trial',0);bl=Counter()
        for k in K:
            for ar in AR:self.ok379[k,ar]=sc[k][ar+'_joined']>sc[k]['parent']
        save(self.d/'adopt.json',{k+'_'+a:v for (k,a),v in self.ok379.items()})
        for w in range(self.cfg['blind_panels']):co,_=self.block('blind',w);bl.update(co)
        return dict(trial=tr,blind=bl)
