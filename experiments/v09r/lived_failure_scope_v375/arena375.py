from pathlib import Path
import os,sys,gzip
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
E=Path(__file__).resolve().parent;P4=E.parent/'practice_localization_v374';P3=E.parent/'test_abstention_v373';sys.path.insert(0,str(P4))
from run374 import DispatchStudy,data,public,nn,alg,B,rd,read,save,utc,np,E371,E372
import rfl_lived_failure_scope_v375 as M
from collections import Counter
C=read(E/'contract.json');K=C['histories'];MAIN=('uniform','contrast')
def dump(p,d):np.savez_compressed(p,**d)
class Study(DispatchStudy):
    def __init__(self,i,cfg,root):
        super().__init__(i,cfg);self.d=root/str(i);self.d.mkdir();self.ar=cfg['arms'];self.live={};self.mem={};self.oldF={}
        ff=rd(E371/'run1'/str(i)/'frozen.npz');fr=rd(P3/'run1'/str(i)/'frozen.npz');be=read(E372/'run2'/str(i)/'frozen.json');self.layouts375=read(P4/'run1'/str(i)/'frozen.json')
        self.b={k:nn.Bundle(**{a:ff[k+'_live_'+a] for a in ('public','each','freq','gate')}) for k in K};self.beta={k:np.asarray(be[k+'_active']) for k in K}
        self.rep={k:tuple(fr[k+'_reply_live_'+a] for a in ('response','gate')) for k in K}
        for k in K:
            for ar in self.ar:self.live[k,ar]=np.zeros(M.D)
            for ar in MAIN:self.mem[k,ar]=M.Memory(cfg['ridge'],cfg['contrast_ridge'])
    def inputs(self,P,j,ph,folder):
        cfg=self.cfg;ix=P['ix'];n=len(ix);at=np.arange(n);rng=np.random.default_rng(np.random.SeedSequence([cfg['lottery'],self.i,j,list(cfg['phases']).index(ph)]))
        coin=rng.random(n);q={};temp={};obs=public(P,ix);obs.update(coin=coin);un=np.zeros(n,bool)
        for k in K:
            z,m0,b,tie=data(P['pred'][k],ix,self.b[k],self.beta[k]);r=alg.reply(z,b,m0,tie,self.b[k].freq,self.rep[k])
            gate=[alg.plan(v,coin,cfg['price'],cfg['slate']) for v in (b['b']*m0,r['value'])];freq=self.b[k].freq
            ap=(b['a'],r['a']);free=(b['a0'],r['a0']);vm=(b['m'],r['m'])
            temp[k]=z,ap,free,vm,freq;plans=self.layouts375[k]
            for lab,num in plans.items():
                q[k,lab]=gate[num>>2];obs[k+'_'+lab+'_q']=gate[num>>2]
                if lab=='loc' or ph in ('trial','blind','life'):un|=gate[num>>2]
        dump(folder/'before.npz',dict(**obs,notice_mask=un))
        s=self.notice(P,ix,un);X={};p={};base={};other={}
        for k in K:
            z,ap,free,vm,freq=temp[k]
            for lab,num in self.layouts375[k].items():
                if lab=='whole' and ph not in ('trial','blind','life'):continue
                mask=q[k,lab];ids=np.flatnonzero(mask);b=free[(num>>1)&1].copy();m=vm[(num>>1)&1]@freq
                b[ids]=ap[num&1][ids,s[ids]-3];m[ids]=vm[num&1][ids,s[ids]-3]
                if lab=='loc':base[k]=b;X[k],p[k]=M.features(z,b,mask,s,m)
                else:other[k]=b
        return dict(x=X,p=p,b=base,other=other,q=q,notice=s,rng=rng,ix=ix,root=P['roots'][ix],goal=P['goal'][ix],reads=int(un.sum()))
    def parameters(self):
        fit={};memo={}
        for k in K:
            for ar in MAIN:memo[k,ar]=self.mem[k,ar].weights()
            for ar in self.ar:fit[k,ar]=memo[k,ar]['scope'] if ar in MAIN else memo[k,'contrast'][ar]
        return fit,memo
    def snapshot(self,path):
        fit,memo=self.parameters();out={}
        for (k,ar),old in self.live.items():out[k+'_'+ar+'_live']=old;out[k+'_'+ar+'_fit']=fit[k,ar]
        for (k,ar),st in self.mem.items():
            t=k+'_'+ar+'_'
            for name,ls in [('F',st.fail),('P',st.map),('C',st.chk)]:out[t+name+'A']=ls.A;out[t+name+'r']=ls.r
            out[t+'G']=st.gram;out[t+'y']=st.cross;out[t+'gamma']=memo[k,ar]['gamma']
        dump(path,out)
    def policies(self,h,phase,props):
        out={}
        for k in K:
            b=h['b'][k];x=h['x'][k];p=h['p'][k];out[k+'_loc']=b;out[k+'_whole']=h['other'][k]
            for ar in self.ar:
                t=k+'_'+ar;out[t]=b^(M.score(x,p,self.live[k,ar])>0)
                if phase=='trial':out[t+'_new']=b^(M.score(x,p,props[k,ar])>0)
        return out
    def single(self,P,l,action,phase):
        ix=P['ix'];j=ix[l];f=P['f'];z=f['at'][j];r=P['ids'][z];op=f['op'][z];arr=f['arr'][z];move=int(P['a'][j]) if action else None
        ep=B.p.Port(*self.native_args(r),when=1,move=move)
        z0,n,tr=self.path(r,phase,(1,move) if action else None,ep,op,arr);return z0,n,tr[0]
    def life(self,P,h,folder):
        start=Counter(self.cost);ix=h['ix'];n=len(ix);actions=self.policies(h,'life',None);oc=np.full((n,2),-1,int);length=oc.copy();actions_np=dict(**actions,notice=h['notice'])
        for k in K:actions_np[k+'_X']=h['x'][k];actions_np[k+'_prior']=h['p'][k]
        dump(folder/'actions.npz',actions_np)
        # Non-opportunity tasks continue under the unchanged inherited ordinary action.
        need=np.stack(list(actions.values()));prefix={}
        for l in range(n):
            for act in np.unique(need[:,l]):
                oc[l,int(act)],length[l,int(act)],prefix[l,int(act)]=self.single(P,l,bool(act),'life')
        f=P['f'];at={int(z):j for j,z in enumerate(f['at'])};used=set(map(int,ix));ep0=0
        for z,r in enumerate(P['ids']):
            j=at.get(z)
            if j in used:continue
            if j is None:
                t=f['ts'][z];key=None if t<0 else B.path_key(t,f['s0'][z] if t==0 else f['s1'][z])
            else:key=(1,int(P['a'][j])) if P['orig'][j] else None
            ep=f['ep'][z] if key is None else B.p.Port(*self.native_args(r),when=key[0],move=key[1])
            self.path(r,'life',key,ep,f['op'][z],f['arr'][z]);ep0+=int(key is not None)
        own={};sel={};seen={};ap={};stat={}
        for k in K:
            for ar in MAIN:
                t=k+'_'+ar;mv=actions[t].astype(int);own[t]=oc[np.arange(n),mv];seen[t]=np.flatnonzero((own[t]&h['goal'])==0)
            size=min(self.cfg['failures'],*(len(seen[k+'_'+ar]) for ar in MAIN));co=h['rng'].random(n)
            for ar in MAIN:
                t=k+'_'+ar;ii=seen[t];sel[t]=np.sort(ii[np.argsort(co[ii],kind='stable')[:size]])
        dump(folder/'observed.npz',dict(physical_z=oc,physical_n=length,**own))
        dump(folder/'replay_selection.npz',sel)
        # Replay is after own factual observation. Do not serve the other lane's earlier route as a replay.
        cache={};alt=np.full_like(oc,-1);steps=alt.copy();rows={}
        for k in K:
            for ar in MAIN:
                t=k+'_'+ar;ii=sel[t];mv=actions[t][ii].astype(int);before=own[t][ii]
                after=[]
                for l,a in zip(ii,mv):
                    key=(int(l),1-int(a))
                    if key not in cache:
                        z,nstep,first=self.single(P,key[0],key[1],'replay');assert first==prefix[int(l),int(a)]
                        cache[key]=z;alt[key]=z;steps[key]=nstep
                    after.append(cache[key])
                after=np.asarray(after,int);z0=np.where(mv,after,before);z1=np.where(mv,before,after);u=np.array([B.utility(a,b,g) for a,b,g in zip(z0,z1,h['goal'][ii])],int)
                delta=(1-2*h['b'][k][ii].astype(int))*u;gain=(1-2*mv)*u;rows[t+'_effect']=delta
                st=self.mem[k,ar];self.oldF[k,ar]=st.fail.head(st.r).copy();st.fail.add(h['x'][k][ii],delta-h['p'][k][ii])
                stat[t]=dict(failures=len(seen[t]),replayed=len(ii),restored=int(((after&h['goal'][ii])!=0).sum()),better=int((gain>0).sum()),worse=int((gain<0).sum()),same=int((gain==0).sum()),route_steps=int(steps[ii,1-mv].sum()))
        dump(folder/'replay_results.npz',dict(alt_z=alt,alt_n=steps,**rows))
        # Physical prefix: for eligible roots this path wrapper starts anew after the selection prefix.
        co=Counter(self.cost)-start;co.update(opened=len(P['ids']),screen_extra=ep0+n,physical_steps=co['steps']+ep0+n,physical_reads=h['reads'],replay_routes=len(cache))
        return stat,co
    def practice(self,P,h,folder,ph):
        n=len(h['ix']);idx=np.arange(n);pre={'notice':h['notice']};plans={};probs={};fcs={};altplan={};union=np.zeros(n,bool)
        for k in K:
            x=h['x'][k];p=h['p'][k];pre[k+'_x']=x;pre[k+'_p']=p;pre[k+'_base']=h['b'][k]
            cf=h['rng'].random((4,n));pre[k+'_lotteries']=cf
            for ar in MAIN:
                t=k+'_'+ar;m=self.mem[k,ar];W=m.weights();fc=M.tastes(x,p,W);fcs[t]=fc;pre[t+'_forecast']=fc
                if ph=='map':
                    ii=np.sort(np.argsort(cf[0],kind='stable')[:self.cfg['map_tickets']]);plans[t]=ii
                else:
                    pair,pr,need=M.pairs(x,fc,cf,self.cfg['test_pairs'],ar=='contrast');plans[t]=pair;probs[t]=pr;pre[t+'_prob']=pr;pre[t+'_need']=need
                    if ar=='contrast':
                        prev=m.weights(self.oldF[k,ar]);shadow,_,_=M.pairs(x,M.tastes(x,p,prev),cf,self.cfg['test_pairs'],True)
                        altplan[t]=shadow;pre[t+'_without_latest_failure_replay']=shadow
                pre[t+'_index']=plans[t];union[plans[t].ravel()]=True
        dump(folder/'plans_and_predictions.npz',pre)
        at=np.flatnonzero(union);out,co,_=self.outcomes(ph,P,h['ix'][at],False);dump(folder/'raw.npz',dict(rows=at,**out));u=np.zeros(n,int);u[at]=out['y'];stat={}
        for k in K:
            d=(1-2*h['b'][k].astype(int))*u;x=h['x'][k];p=h['p'][k]
            for ar in MAIN:
                t=k+'_'+ar;mem=self.mem[k,ar];ii=plans[t];ev=ii.ravel();new=d[ev];fc=fcs[t][ev]
                if ph=='map':mem.map.add(x[ev],new-p[ev])
                else:
                    pr=probs[t];weight=(len(ev)/n)/pr
                    mem.pairs(x[ii],(d-p)[ii],weight)
                v=dict(tickets=len(ev),better=int((new>0).sum()),worse=int((new<0).sum()),route_steps=int(np.sum((out['n0']+out['n1'])[np.searchsorted(at,ev)])),fscore=((fc-new[:,None])**2).sum(0).tolist())
                if ph=='test':
                    sep=d[ii[:,0]]-d[ii[:,1]];df=fcs[t][ii[:,0]]-fcs[t][ii[:,1]]
                    v.update(pairs=len(ii),nonzero_order=int((sep!=0).sum()),ordered=((np.sign(df)==np.sign(sep[:,None]))&(sep[:,None]!=0)).sum(0).tolist(),forecast_difference_loss=((df-sep[:,None])**2).sum(0).tolist(),replay_changed_selected=len(set(ev)-set(altplan[t].ravel())) if t in altplan else 0)
                stat[t]=v
        co['physical_reads']=h['reads'];return stat,Counter(co)
    def evaluate(self,P,h,folder,ph,props):
        actions=self.policies(h,ph,props);pr={'notice':h['notice'],**actions}
        for k in K:
            pr[k+'_X']=h['x'][k];pr[k+'_prior']=h['p'][k]
            for ar in MAIN:pr[k+'_'+ar+'_forecast']=M.tastes(h['x'][k],h['p'][k],self.mem[k,ar].weights())
        dump(folder/'actions.npz',pr)
        ix=h['ix'];raw,co,_=self.outcomes(ph,P,ix,True);dump(folder/'raw.npz',raw);stat={}
        for k in K:
            for t in actions:
                if not t.startswith(k+'_'):continue
                d=(actions[t].astype(int)-h['b'][k].astype(int))*raw['y']
                reads=int(h['q'][k,'whole' if t==k+'_whole' else 'loc'].sum())
                stat[t]=dict(changed=int((actions[t]!=h['b'][k]).sum()),better=int((d>0).sum()),worse=int((d<0).sum()),reads=reads,ticks=int(40*d.sum()-reads+h['q'][k,'loc'].sum()))
        co['physical_reads']=h['reads'];return stat,Counter(co)
    def block(self,ph,j,prop=None):
        folder=self.d/f'{j:03}_{ph}';folder.mkdir()
        with gzip.open(folder/'routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
            self.f=f;P=self.frame(ph,j);h=self.inputs(P,j,ph,folder)
            if ph=='life':s,co=self.life(P,h,folder)
            elif ph in ('test','map'):s,co=self.practice(P,h,folder,ph)
            else:s,co=self.evaluate(P,h,folder,ph,prop)
            self.free(P);save(folder/'done.json',dict(source=self.i,phase=ph,panel=j,stats=s,physical=co))
        return s,co
    def wave(self,j):
        self.snapshot(self.d/f'{j:03}_entry.npz');co=Counter()
        for ph in ('life','map','test'):
            s,c=self.block(ph,j);co.update(c)
        props,_=self.parameters();self.snapshot(self.d/f'{j:03}_proposal.npz');stats,c=self.block('trial',j,props);co.update(c);margin={}
        for (k,ar),w in props.items():
            t=k+'_'+ar;g=stats[t+'_new']['ticks']-stats[t]['ticks'];margin[t]=g
            if g>0:self.live[k,ar]=w.copy()
        save(self.d/f'{j:03}_adopt.json',margin);return co
