from pathlib import Path
import os,sys,json,gzip,time,argparse
for e in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[e]='1'
E=Path(__file__).resolve().parent;P9=E.parent/'rival_scope_v379';sys.path.insert(0,str(P9))
from arena379 import old,P8,prev,np,B,M,rd,read,save,dump,utc,K,public,Counter,m,Tree,make,STATE_NAMES
from concurrent.futures import ProcessPoolExecutor
C=read(E/'contract_wirefix.json');AR=('uniform','adaptive')
class Investigator:
    def __init__(self):self.hist={j:[] for j in range(2)};self.mu=np.full(2,.5);self.tree=[Tree(),Tree()]
    def forecast(self,x):return np.column_stack([(t.predict(x,1)[0][:,0]+a).clip(0,1) for a,t in zip(self.mu,self.tree)])
    def add(self,x,which,w,y):
        for a in range(2):
            z=which==a
            if z.any():self.hist[a].append((x[z],w[z],y[z]))
            if not self.hist[a]:continue
            X,W,Y=[np.concatenate(v) for v in zip(*self.hist[a])];u=(W@Y+.5)/(W.sum()+1);self.mu[a]=u;self.tree[a]=Tree.fit(X,Y[:,None].astype(float),W,np.full((len(Y),1),u))
class Study(old.Study):
    def __init__(self,i,cfg,r):
        super().__init__(i,cfg,r);d=P8/'run1'/str(i);self.theta=rd(d/'frozen.npz');self.parent_ok=read(d/'adopt.json');self.inv={(k,a):Investigator() for k in K for a in AR};self.accept={}
    def route(self,P,j,e,a,ep,obs):
        if ep is None:ep=self.reach(P,j,e)
        p=ep.public();assert [*p[0],p[1]]==obs
        ep.when=2;ep.move=a-1 if a else None;tr=ep.finish();path=B.p.compact(tr);return int(tr.result),path
    def block(self,ph,w):
        train=ph=='practice';blind=ph=='blind';d=self.d/f'{w:02}_{ph}';d.mkdir()
        with open(os.devnull,'w') as stream:self.f=stream;P=self.frame(ph,w);h=self.early_inputs(P,w,ph,d)
        ix=h['ix'];n=len(ix);pub=public(P,ix);g=h['goal'];rng=h['rng'];perm=rng.permutation(n);randomside=rng.integers(0,2,n);greedy=rng.random(n)>=.5;omit=rng.random(n);tie=rng.integers(0,2,n)
        initial=dict(perm=perm,randomside=randomside,greedy=greedy,omit=omit,tie=tie,paid=h['notice']);epool={};obs={};startkeys={};coreparts={}
        def public_eps(l,e):
            k=(int(l),int(e))
            if k not in obs:
                ep=self.reach(P,ix[l],e);p=ep.public();obs[k]=[*p[0],p[1]];epool[k]=ep
            return obs[k]
        def think(k,ls,es):
            xx=h['x'][k][ls];am,cnt=coreparts[k];arr=pub['arr'][ls];ob=np.array([public_eps(l,ee) for l,ee in zip(ls,es)],int)
            core=np.c_[xx,es,np.eye(4)[pub['offer'][ls]],prev.frame(arr),am[ls],cnt[ls]]
            x=prev.design(core,prev.frame(ob),es,g[ls]);pb=self.pb(k,x);hh=make(x,es,g[ls],arr,ob,am[ls],cnt[ls],pb,self.theta[k+'_matched'],self.parent_ok[k+'_matched'])
            return hh,core
        for k in K:
            xx=h['x'][k];es=h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0);hh=np.array([self.bk[k].get(prev.sig(x,gg,o),np.zeros(3,int)) for x,gg,o in zip(xx,g,pub['offer'])]);coreparts[k]=((hh[:,0]>0)&(hh[:,2]>0),np.log1p(hh.sum(1)));startkeys[k]=es;initial[k+'_early']=es
        dump(d/'early.npz',initial);H={};lived={};plans={};co=Counter(opened=len(P['ids']),eligible=n,notice=h['reads'])
        for k in K:
            hh,c=think(k,np.arange(n),startkeys[k]);H[k]=hh
            for z in ('parent','obs','b'):plans[k+'_'+z]=hh[z]
            plans[k+'_core']=c
        dump(d/'parent_issued.npz',plans)
        fact={};saved={};sel={};given={};preq={};requests={};dom={};scores={};raw={}
        with gzip.open(d/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
            def record(l,e,a,typ,cache):
                key=int(l),int(e),int(a)
                if key not in cache:
                    ob=public_eps(l,e);z,path=self.route(P,ix[l],e,a,epool.pop(key[:2],None),ob);assert path[2][0]+[path[2][1]]==ob
                    pubpath=[[[int(value) for value in v[0]],int(v[1]),int(v[2])] for v in path];cache[key]=z,pubpath;co.update({typ+'_routes':1,typ+'_steps':len(path)})
                    log.write(json.dumps([typ,*key,z,pubpath],separators=(',',':'))+'\n')
                return cache[key]
            for k in K:
                es=startkeys[k];par=H[k]['parent'];z=np.array([record(l,es[l],a,'factual',lived)[0] for l,a in enumerate(par)],int);fact[k]=z;fail=(z&g)==0
                nmax=self.cfg['tickets'] if train else self.cfg['held_tickets'];ls=perm[fail[perm]][:nmax];sel[k]=ls;endF=[]
                for l in ls:
                    _,path=lived[int(l),int(es[l]),int(par[l])];actual=np.array([v[2] for v in path]);nom=np.array([v[1] for v in path]);last=np.array(path[-1][0],int)
                    endF.append(np.r_[H[k]['ct'][l],(z[l]&1)>0,(z[l]&2)>0,len(path),np.sum(actual[1:]!=actual[:-1]),np.mean(actual!=nom),np.eye(4)[actual].mean(0),np.eye(4)[actual[1]],np.eye(4)[actual[2]],last[1:8],(last[8]&1)>0,(last[8]&2)>0])
                X=np.asarray(endF,float).reshape(len(ls),len(STATE_NAMES)+26);given[k]=X;preq[k+'_selected']=ls;preq[k+'_history']=X;cc={};Pq={}
                for ar in AR:
                    inv=self.inv[k,ar];pro=inv.forecast(X);best=np.where(pro[:,1]>pro[:,0],1,np.where(pro[:,1]<pro[:,0],0,tie[ls]));const=int(inv.mu[1]>inv.mu[0]);ca=np.full(len(ls),const,int)
                    chosen=randomside[ls] if ar=='uniform' else np.where(greedy[ls],best,randomside[ls]);pr=np.full(len(ls),.5) if ar=='uniform' else .25+.5*(chosen==best)
                    preq[k+'_'+ar+'_p']=pro;preq[k+'_'+ar+'_prop']=pr;preq[k+'_'+ar+'_mu']=inv.mu;cc[ar+'_candidate']=best;cc[ar+'_constant']=ca;cc[ar+'_buy']=chosen;Pq[ar]=pr
                    if blind:cc[ar]=best if self.accept[k,ar] else ca
                cc['late']=np.zeros(len(ls),int);cc['early']=np.ones(len(ls),int);cc['coin']=randomside[ls]
                for nm,c in cc.items():preq[k+'_c_'+nm]=c
                requests[k]=cc;dom[k]=Pq
            dump(d/'factual.npz',fact);dump(d/'inquiries_before_alternative.npz',preq)
            # Only now can an earlier alternative reveal its changed t2 frame.
            paid={};audit={};menus={}
            for k in K:
                ls=sel[k];cc=requests[k];es=startkeys[k];need=np.ones(len(ls),bool) if not train else (cc['uniform_buy']|cc['adaptive_buy']).astype(bool)
                ecf=np.full(len(ls),-1,int);nomcf=ecf.copy();obsnew=np.full((len(ls),10),-1,int);cnew=np.zeros((len(ls),prev.CORE))
                if need.any():
                    idx=ls[need];alt,c=think(k,idx,~es[idx]);ecf[need]=alt['parent'];nomcf[need]=alt['obs'][:,9];obsnew[need]=alt['obs'];cnew[need]=c
                menu=np.full((len(ls),2,3),-1,int);fourth=np.full(len(ls),-1,int)
                for j,l in enumerate(ls):
                    for fam in range(2):
                        if train and not any(cc[a+'_buy'][j]==fam for a in AR):continue
                        nom=nomcf[j] if fam else H[k]['obs'][l,9];natural=ecf[j] if fam else H[k]['parent'][l];legal=[a for a in range(5) if a!=nom+1 and a!=natural]
                        if fam:
                            cut=int(3*omit[l]);fourth[j]=legal.pop(cut);menu[j,fam]=[natural,*legal]
                        else:menu[j,fam]=legal
                for nm,arr in [('menu',menu),('extra',fourth),('cf_parent',ecf),('cf_obs',obsnew),('cf_core',cnew)]:raw[k+'_'+nm]=arr
                menus[k]=menu,fourth
            dump(d/'issued_packs.npz',raw);raw={}
            for k in K:
                ls=sel[k];es=startkeys[k];menu,fourth=menus[k];cc=requests[k];zz=np.full_like(menu,-1);ns=np.zeros_like(menu);extra=np.full(len(ls),-1,int)
                for j,l in enumerate(ls):
                    _,f0=lived[int(l),int(es[l]),int(H[k]['parent'][l])]
                    for fam in range(2):
                        for col,a in enumerate(menu[j,fam]):
                            if a<0:continue
                            z,tr=record(l,int(es[l])^fam,int(a),'practice_route' if train else 'measured_route',paid)
                            assert tr[0]==f0[0] and tr[1][:2]==f0[1][:2]
                            if not fam:assert tr[:2]==f0[:2]
                            zz[j,fam,col]=z;ns[j,fam,col]=len(tr)
                    if blind:extra[j]=record(l,int(es[l])^1,int(fourth[j]),'held_fourth',audit)[0]
                zp=fact[k][ls];gg=g[ls];v=(zz>=0)&((zz&gg[:,None,None])!=0)&((zp[:,None,None]&~zz)==0);hit=v.any(2);rr=np.arange(len(ls))
                for ar in AR:
                    if train:
                        chosen=cc[ar+'_buy'];assert (zz[rr,chosen]>=0).all();self.inv[k,ar].add(given[k],chosen,1/dom[k][ar],hit[rr,chosen].astype(float))
                if not train:scores[k]={nm:int(hit[rr,vv].sum()) for nm,vv in cc.items()}
                raw[k+'_z']=zz;raw[k+'_steps']=ns;raw[k+'_hit']=hit;raw[k+'_extra_z']=extra
            dump(d/'observed.npz',raw)
        ff=P['f'];at={int(o):j for j,o in enumerate(ff['at'])};el=set(ix);more=0;tails=[]
        for pos,root in enumerate(P['ids']):
            j=at.get(pos)
            if j in el:continue
            if j is None:
                t=ff['ts'][pos];key=None if t<0 else B.path_key(t,ff['s0'][pos] if t==0 else ff['s1'][pos])
            else:key=(1,int(P['a'][j])) if P['orig'][j] else None
            ep=ff['ep'][pos] if key is None else B.p.Port(*self.native_args(root),when=key[0],move=key[1]);end=ep.finish();tails.append([root,int(end.result),len(B.p.compact(end))]);more+=int(key is not None)
        tail=np.asarray(tails,int).reshape(-1,3);dump(d/'tail.npz',dict(root_z_steps=tail));pref=n+more
        assert not epool
        co.update(tail_steps=int(tail[:,2].sum()),overhead=pref,steps=co['factual_steps']+co['practice_route_steps']+co['measured_route_steps']+co['held_fourth_steps']+pref+int(tail[:,2].sum()))
        self.free(P);save(d/'done.json',dict(physical=co,scores=scores));return co,scores
    def run(self):
        tr=Counter();bl=Counter()
        for j in range(self.cfg['waves']):co,_=self.block('practice',j);tr.update(co)
        save(self.d/'frozen.json',{k+'_'+a:dict(mu=inv.mu.tolist(),trees=[t.nodes for t in inv.tree]) for (k,a),inv in self.inv.items()});co,trial=self.block('trial',0)
        for k in K:
            for ar in AR:self.accept[k,ar]=bool(trial[k][ar+'_candidate']>trial[k][ar+'_constant'])
        save(self.d/'adopt.json',{k+'_'+a:z for (k,a),z in self.accept.items()})
        for j in range(self.cfg['blind_panels']):q,_=self.block('blind',j);bl.update(q)
        return dict(source=self.i,training=tr,trial=co,blind=bl)
def child(arg):
    i,cfg,r=arg;B.setup_cpu();return Study(i,cfg,r).run()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();cfg=C.copy();r=E/('wire2' if a.wire else 'run2')
    if a.wire:cfg.update(seed=38079221,lottery=38068089,sources=[0],phases=dict(practice=180,trial=240,blind=240),starts=dict(practice=696000000,trial=702000000,blind=708000000),waves=2,blind_panels=1,tickets=8,held_tickets=12)
    r.mkdir();now=time.monotonic();save(r/'start.json',dict(cfg=cfg,utc=utc(),pins=B.pin([E/'contract_wirefix.json',E/'MODEL.md',Path(__file__),P9/'learner379.py',P9/'arena379.py',P8/'run1/exit.json',*[P8/'run1'/str(i)/f for i in cfg['sources'] for f in ('frozen.npz','adopt.json')]])))
    with ProcessPoolExecutor(max_workers=len(cfg['sources'])) as pool:rows=list(pool.map(child,[(i,cfg,r) for i in cfg['sources']]))
    save(r/'exit.json',dict(complete=True,utc=utc(),elapsed=time.monotonic()-now,physical={ph:sum((r[ph] for r in rows),Counter()) for ph in ('training','trial','blind')},sources=rows))
if __name__=='__main__':main()
