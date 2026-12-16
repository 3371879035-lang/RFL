from pathlib import Path
import sys,os,time,traceback
E=Path(__file__).resolve().parent;D3=E.parent;sys.path.insert(0,str(D3))
from arena383 import Study as Common,CFG,rd,read,save,dump,utc,B,K,Counter,public,prev,M,np,gzip,json
from learn383 import Timing,context,value,pick
from concurrent.futures import ProcessPoolExecutor
C=read(E/'config.json');ROLES=('original','mask','refit')
class Study(Common):
    def fit(self,oldroot):
        w=oldroot/str(self.i);f=rd(w/'frozen383.npz');self.prevkeep=read(w/'adopt.json');cfg=self.cfg;self.m={};self.beta={};out={}
        for k in K:
            t=k+'_';m=Timing(f[t+'wn'].shape[0],cfg);self.m[k]=m
            for nm in m.snapshot():setattr(m,nm,f[t+nm])
            p=m.wg.shape[0];H=np.zeros((p,p));c=np.zeros(p);alln=kept=0
            for j in range(read(oldroot/'train_end.json')['waves']):
                b=w/f'{j:03}_practice'
                with np.load(b/'before_read.npz') as h,np.load(b/'t2_before_execution.npz') as q,np.load(b/'terminal.npz') as z:
                    sel=h['sel'];use=q[t+'now'][sel]!=0;xs=q[t+'gx'][sel][use];v=z[t+'prospective_option_test'][:,0];assert (v[~use]==0).all();y=v[use]-q[t+'prior'][sel,0][use];H+=xs.T@xs;c+=xs.T@y;alln+=len(sel);kept+=int(use.sum())
            self.beta[k]=np.linalg.solve(H+cfg['option_reg']*np.eye(p),c);out[t+'B']=self.beta[k];out[t+'counts']=np.array([alln,kept])
        dump(self.d/'fits.npz',out)
    def direct(self,ph,j):
        d=self.d/f'{j}_{ph}';d.mkdir();held=ph=='blind';cfg=self.cfg
        with open(os.devnull,'w') as stream:self.f=stream;P=self.frame(ph,j);h=self.early_inputs(P,j,ph,d)
        ix=h['ix'];n=len(ix);ii=np.arange(n);g=h['goal'];pub1=public(P,ix);h1=prev.frame(pub1['arr']);before=rd(d/'before.npz');rng=h['rng'];order=rng.permutation(n);rand=rng.random(n);fu=rng.random(n);need=np.zeros(n,bool);di={};se=dict(order=order,rand=rand,fake=fu)
        for k in K:
            t=k+'_';xx=h['x'][k];early=(h['b'][k]^(M.score(xx,h['p'][k],self.early[k])>0)).astype(int);bc=np.array([self.bk[k].get(prev.sig(v,u,o),np.zeros(3,int)) for v,u,o in zip(xx,g,pub1['offer'])]);core=np.c_[xx,early,np.eye(4)[pub1['offer']],h1,(bc[:,0]>0)&(bc[:,2]>0),np.log1p(bc.sum(1))]
            pen=self.policy[k].propose(core,g,before[t+'loc_q'],order,rand,fu);need|=pen.ask;di[k]=dict(core=core,pen=pen);se[t+'core']=core;se[t+'ask']=pen.ask
        dump(d/'before_new_read.npz',se);paid=h['notice'].copy();new=need&(paid<0);paid[new]=self.notice(P,ix,new)[new];early={}
        for k in K:
            t=k+'_';z=di[k];pen=z['pen'];pl=self.policy[k].commit(pen,paid[pen.ask]);early[t+'paid']=np.where(pen.ask,paid,-1);early[t+'e']=pl['early_offer'];early[t+'cmd']=pl['command'];z.update(pl=pl,e=pl['early_offer'],cmd=pl['command'])
        dump(d/'early.npz',early);ob2={};pool2={}
        def see(l,e):
            key=int(l),int(e)
            if key not in ob2:
                ep=self.reach(P,ix[l],int(e));v=ep.public();ob2[key]=[*v[0],v[1]];pool2[key]=ep
            return ob2[key]
        def epi(l,e):
            key=int(l),int(e)
            if key in pool2:return pool2.pop(key)
            return self.reach(P,ix[l],int(e))
        t2={}
        for k in K:
            t=k+'_';z=di[k];c=z['cmd'];e=z['e'];core=z['core'];obs=np.array([see(l,v) for l,v in enumerate(e)]);nat=np.full(n,-1,int);local=np.zeros((n,5,3))
            for f in (0,1):
                sel=ii[(c==2)==bool(f)]
                if len(sel):nat[sel],local[sel]=self.branch(k,core[sel],g[sel],f,obs[sel])
            rr=self.policy[k].respond(z['pl'],obs,nat,local);base=np.where(rr==0,obs[:,9],rr-1);x=context(core,g,e,c,base,obs,local);b=self.m[k].begin(x,base);I=b['now']!=0
            adv=dict(original=b['used'][:,0],mask=I*b['used'][:,0],refit=I*(b['prior'][:,0]+b['gx']@self.beta[k]))
            when={r:pick(np.c_[v,b['used'][:,1]])[0] for r,v in adv.items()};eq=np.array_equal;assert eq(when['original'],b['when']);z.update(x=x,b=b,base=base,when=when)
            for nm,val in dict(obs=obs,nat=nat,local=local,x=x,base=base,now=b['now'],plan=b['plan'],pri=b['prior'],gfeat=b['gx'],wait_value=b['used'][:,1],**{r+'_now_value':v for r,v in adv.items()},**{r+'_when':v for r,v in when.items()}).items():t2[t+nm]=val
        dump(d/'choose_before_t2_step.npz',t2);late={};keys_all=set();pool3={};seen3={}
        def step2(l,e,u):
            ep=epi(l,e);ep.when=2;ep.move=None if int(u)==ob2[int(l),int(e)][9] else int(u);ep.step()
            assert ep.receipt['submitted']==u and ep.receipt['executed']==ep.trace[-1].at.action
            if ep.live:r=ep.public();ob=[*r[0],r[1]]
            else:ob=[-1]*10
            return ep,(ob,int(ep.receipt['executed']),bool(ep.live))
        for k in K:
            t=k+'_';z=di[k];when=z['when'];base=z['base'];e=z['e'];li=ii[np.logical_or.reduce([q==2 for q in when.values()])];rfun=np.zeros(n,int);rows=[];acts=[];lv=[]
            for l in li:
                key=(int(l),int(e[l]),int(base[l]))
                if key not in seen3:pool3[key],seen3[key]=step2(*key)
                ob,a,v=seen3[key];rows.append(ob);acts.append(a);lv.append(v)
            ob=np.array(rows,int).reshape(-1,10);act=np.asarray(acts,int);alive=np.asarray(lv,bool)
            if len(li):
                b={a:v[li] for a,v in z['b'].items()};qq=self.m[k].arrived(z['x'][li],b,ob,alive,act);rfun[li]=qq['receipt']
            z['paths']={};z['ops']={};late[t+'wait_rows']=li;late[t+'reached']=ob;late[t+'executed']=act;late[t+'live']=alive;late[t+'receipt_cmd']=rfun[li]
            for r in ['keep',*ROLES]:
                w0=np.zeros(n,int) if r=='keep' else when[r];now=z['b']['now'];u=np.where((w0==1)&(now>0),now-1,base);v=np.where((w0==2)&(rfun>0),rfun-1,-1)
                z['paths'][r]=[(int(l),int(e[l]),int(u[l]),int(v[l])) for l in ii];keys_all.update(z['paths'][r]);late[t+r+'_req2']=u;late[t+r+'_req3']=v
        dump(d/'after_actual_t2.npz',late);ends={};pc=Counter(opened=len(P['ids']),eligible=n,already_paid=h['reads'],base_new_reads=int(new.sum()))
        with gzip.open(d/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fs:
            for key in sorted(keys_all):
                l,e,u,v=key;ky=key[:3];ep=pool3.pop(ky) if ky in pool3 else step2(*ky)[0]
                if v>=0:assert ep.live and v!=ep.public()[1];ep.when=3;ep.move=v
                out=ep.finish();path=[[[int(i) for i in a[0]],int(a[1]),int(a[2])] for a in B.p.compact(out)];ends[key]=int(out.result),len(path);fs.write(json.dumps([*key,int(out.result),path],separators=(',',':'))+'\n');pc.update(routes=1,route_steps=len(path))
        assert not pool2 and not pool3;end={};sc={}
        for k in K:
            t=k+'_';z=di[k];ar={r:np.array([ends[ky][0] for ky in ks]) for r,ks in z['paths'].items()};base=ar['keep'];Y={r:value(base,v,g) for r,v in ar.items()};old=Y['original'] if self.prevkeep[t+'timing'] else Y['keep'];end[t+'incumbent_y']=old;sc[k]={}
            for r in ar:
                end[t+r+'_z']=ar[r];end[t+r+'_y']=Y[r];delta=Y[r]-old
                if r!='keep':
                    sc[k][r]=int(delta.sum())
                    if held:end[t+r+'_used_delta']=delta if self.adopt[k,r] else np.zeros(n,int)
        dump(d/'terminal.npz',end);ff=P['f'];at={int(v):jj for jj,v in enumerate(ff['at'])};eligible=set(ix);tail=[];over=0
        for pos,root in enumerate(P['ids']):
            h0=at.get(pos);ep=ff['ep'][pos]
            if h0 in eligible:over+=len(ep.trace);continue
            if h0 is None:
                tm=ff['ts'][pos];u=None if tm<0 else B.path_key(tm,ff['s0'][pos] if tm==0 else ff['s1'][pos])
            else:u=(1,int(P['a'][h0])) if P['orig'][h0] else None
            if u is not None:over+=len(ep.trace);ep=B.p.Port(*self.native_args(root),when=u[0],move=u[1])
            out=ep.finish();tail.append([root,int(out.result),len(out.trace)])
        tail=np.asarray(tail,int).reshape(-1,3);dump(d/'tail.npz',dict(root_z_steps=tail));pc.update(prefix=over,tail_steps=int(tail[:,2].sum()),steps=pc['route_steps']+over+int(tail[:,2].sum()));self.free(P);save(d/'done.json',dict(physical=pc,scores=sc));return pc,sc
def worker(args):
    i,cfg,r,oldroot=args
    try:
        B.setup_cpu();s=Study(i,cfg,r);s.fit(oldroot);trial,sc=s.direct('trial',0);s.adopt={(k,role):sc[k][role]>0 for k in K for role in ROLES};save(s.d/'adopt.json',{k+'_'+a:v for (k,a),v in s.adopt.items()});held=Counter()
        for j in range(cfg['blind_panels']):held.update(s.direct('blind',j)[0])
        return trial,held
    except BaseException:
        (r/f'failure_{i}.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    cfg=dict(C);wire='--wire2' in sys.argv;oldroot=D3/('wire1' if wire else 'run1');r=E/('wire2' if wire else 'run1');assert read(oldroot/'exit.json')['complete']
    if wire:cfg.update(sources=[0],seed=38310997,lottery=38328889,phases=dict(practice=180,trial=240,blind=240),starts=dict(practice=901000000,trial=906000000,blind=910000000),blind_panels=1)
    r.mkdir();files=[Path(__file__),E/'config.json',E/'MODEL.md',D3/'learn383.py',D3/'arena383.py',oldroot/'train_end.json']
    for i in cfg['sources']:files += [oldroot/str(i)/n for n in ('adopt.json','frozen383.npz')]
    save(r/'start.json',dict(cfg=cfg,pins=B.pin(files),utc=utc()));ts=time.monotonic();ok=False;co=[Counter(),Counter()]
    try:
        with ProcessPoolExecutor(max_workers=len(cfg['sources'])) as pp:
            for rr in pp.map(worker,[(i,cfg,r,oldroot) for i in cfg['sources']]):
                for a,v in zip(co,rr):a.update(v)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,elapsed=time.monotonic()-ts,physical=dict(trial=co[0],blind=co[1]),utc=utc()))
if __name__=='__main__':main()
