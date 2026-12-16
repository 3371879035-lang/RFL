from pathlib import Path
import sys,os
E=Path(__file__).resolve().parent;P9=E.parent/'scope_practice_v390';sys.path.insert(0,str(P9))
from action390r import SiteStream,FrozenCase
from transfer390 import B,K,np,json,gzip,read,save,dump,torch,Counter
from model390 import utility
from program391 import Program,MODES,LIVE_NAMES,prefeatures,livefeatures,categories,util
from collections import defaultdict
def combine(parts):return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
def take(D,ids):return {k:v[ids] for k,v in D.items()}
def addroot(r,i):# precommitted rootwise cross-fit partition, not a learner feature
    h=(int(r)^((i+1)*749573))&0xffffffff;h=((h^(h>>16))*0x45d9f3b)&0xffffffff;h=((h^(h>>16))*0x45d9f3b)&0xffffffff;return ((h^(h>>16))%3)==0
class Study391:
    def __init__(self,i,c,r):
        self.i=i;self.c=c;self.s=SiteStream(i,c,r);self.s.public_priors();self.d=self.s.d;self.f=FrozenCase(i,self.s);old=P9/'action1'/str(i);self.old_gate=read(old/'frozen_gate.json');self.old_ad=read(old/'adopt.json')
        self.mem={k:[] for k in K};self.cand={(k,m):Program.empty(m) for k in K for m in MODES};self.kept=dict(self.cand);self.val=Counter();self.chosen={};self.fitted=0
    def snapshot(self,tag):
        save(self.d/(tag+'.json'),{k:{tag0+'_'+m:v[k,m].state() for tag0,v in [('current',self.cand),('retained',self.kept)] for m in MODES} for k in K})
    def fit(self,j):
        self.fitted+=1;used={}
        for z,k in enumerate(K):
            if not self.mem[k]:continue
            D=combine(self.mem[k]);n=len(D['g']);rng=np.random.default_rng(self.c['lottery']+self.i*559+z*73+j*119);ii=np.sort(rng.choice(n,min(n,self.c['max_fit_roots']),replace=False));T=take(D,ii);used[k]=T['id'].tolist()
            for m in MODES:self.cand[k,m]=Program.fit(m,[T],self.c,self.fitted)
        save(self.d/f'generation_{self.fitted:03}_fit_roots.json',used);self.snapshot(f'generation_{self.fitted:03}_offered');self.val.clear()
    def renew(self):
        rec={}
        for k in K:
            for m in MODES:
                nm=k+'/'+m;new=self.val[nm+'/new'];old=self.val[nm+'/old'];ad=new>old;rec[nm]=dict(proposed=int(new),incumbent=int(old),adopted=ad,oldgen=self.kept[k,m].gen,newgen=self.cand[k,m].gen,n=self.val[k+'/n'])
                if ad:self.kept[k,m]=self.cand[k,m]
        save(self.d/f'generation_{self.fitted:03}_decision.json',rec)
    def candidates(self,k,z):
        g=z['g'];old=self.f;inc=z['acts']['checked_linked'] if old.prior[k] else z['acts']['current'];q=old.propose(k,z['t'],g,z['allow'],inc);b=q['base'].copy();case=q['case'];par=self.old_gate[k]
        if self.old_ad[k]:
            wt=0 if par['theta'] is None else q['phi']@par['theta'];b=np.where(q['prior']+wt>0,case,b)
        _,pb,R,_=old.md[k].forward(z['t'],g);X=np.arange(len(g));R[X,z['nom']]=np.eye(4);P=pb[:,None,:,None]*R;bb=np.arange(4)[None,None,:,None];zz=np.arange(4)[None,None,None,:];gain=((zz&~bb)&g[:,None,None,None])!=0;loss=(bb&~zz)!=0
        V=np.stack([(P*(gain&~loss)).sum((2,3)),(P*loss).sum((2,3)),(P*(gain&loss)).sum((2,3))],-1)
        sv=np.c_[np.zeros(len(g)),np.where(z['allow'],V[:,:,0]-V[:,:,1],-np.inf)];sv[X,b+1]=-np.inf
        a=np.where(case!=b,case,sv.argmax(1)-1);assert bool((a!=b).all());ab=np.stack((b,a),1);W=np.concatenate((np.zeros((len(g),1,3)),V),1)[X[:,None],ab+1]
        return ab,case!=b,prefeatures(z['O'],z['Q'],z['A'],g,b,a,case!=b,W)
    def block(self,ph,j):
        c=self.c;practice=ph=='practice';valid=practice and j%c['cycle']>=c['cycle']-c['validation_waves'];discover=practice and not valid;section='discover' if discover else 'check' if valid else ph
        if valid and j%c['cycle']==c['cycle']-c['validation_waves']:self.fit(j)
        sites,P,counts=self.s.public_sites(ph,j);d=self.d/f'{j:03}_{ph}';L={};progs={};all_pre={};cost=Counter(counts);rngs={}
        for z0,k in enumerate(K):
            z=sites[k];g=z['g'];ab,case,pre=self.candidates(k,z);N=len(g);rng=np.random.default_rng(c['lottery']+self.i*9973+z0*439+j*1091+{'practice':0,'trial':5801,'blind':8209}[ph]);rngs[k]=rng
            ix=rng.permutation(N)[:c['preview'] if discover else c['validation_queries']] if practice else np.arange(N);keys=[z['ky'][l] for l in ix];n=len(ix);L[k]=dict(ix=ix,ky=keys,ab=ab[ix],g=g[ix],case=case[ix],pre=pre[ix])
            models={tag+'_'+m:MD[k,m] for tag,MD in [('raw',self.cand),('ret',self.kept)] for m in MODES};progs[k]=models;t=k+'_';pre=pre[ix]
            for name,md in models.items():
                a,v,leaf=md.start(pre[:,0]);all_pre[t+name+'_first']=a;all_pre[t+name+'_first_leaf']=leaf
                if md.mode=='open':
                    b,_,_=md.respond(pre,None,None,None);all_pre[t+name+'_fixed_response']=b
            for nm,x in dict(ids=z['ids'][ix],g=g[ix],ab=ab[ix],case=case[ix],pre=pre,ky=np.array(keys,int),screened_eligible=np.array(N),second=np.array([addroot(i,self.i) for i in z['ids'][ix]],bool)).items():all_pre[t+nm]=x
            cost[k+'/pool']+=n;cost[k+'/eligible']+=N
        # Whole plans choose their first branch before either branch is scouted. The open-loop response is already issued.
        dump(d/'before_first.npz',all_pre);cache={};post={};orders={};wanted=set();selmap={}
        with gzip.open(d/'prefix_feedback.jsonl.gz','xt',encoding='utf8',compresslevel=1) as ff:
            for k in K:
                l=L[k];z=sites[k];n=len(l['g']);t=k+'_';O=np.zeros((n,2,len(LIVE_NAMES)),np.float32);arr=np.zeros((n,2),bool);nom=np.full((n,2),-1,int);foot=0
                for i,ix0 in enumerate(l['ix']):
                    for u in range(2):
                        ky=tuple(map(int,l['ky'][i]))+(int(l['ab'][i,u]),)
                        if ky not in cache:
                            o,q,e=self.s.open_prefix(ky[0],ky[1:]);cache[ky]=(o,q,e);cost['native_preview_steps']+=len(q);ff.write(json.dumps([ky,o,q,e],separators=(',',':'))+'\n')
                        o,q,e=cache[ky];foot+=len(q);assert len(q)==4 and o[:4]==z['O'][ix0] and q[:3]==z['Q'][ix0] and e[:3]==z['A'][ix0]
                        if len(o)==5:arr[i,u]=True;nom[i,u]=o[4][9];O[i,u]=livefeatures(o[3],o[4],q[3],e[3])
                cost[k+'/preview_steps']+=foot;l.update(obs=O,arr=arr,nom=nom);post[t+'obs']=O;post[t+'arr']=arr;post[t+'nom']=nom;pred={};acts={}
                for name,md in progs[k].items():
                    cmd,prob,leaf=md.respond(l['pre'],O,arr,nom);acts[name]=cmd;pred[name]=prob;post[t+name+'_response']=cmd;post[t+name+'_leaf']=leaf;post[t+name+'_pred']=prob.astype(np.float32)
                    if md.mode=='open':assert np.array_equal(cmd,all_pre[t+name+'_fixed_response'])
                # Alternative explanations can concern success at the expense of the retained bit, or predict different actionable responses.
                pa,pb,pr=pred['raw_live'],pred['raw_open'],pred['ret_live'];wa,wb,wr=acts['raw_live'],acts['raw_open'],acts['ret_live']
                lossA=pa[...,2]+pa[...,3];lossB=pb[...,2]+pb[...,3];span=lambda q:q-q[:,:,:1]
                score=(abs(span(lossA)-span(lossB))+abs(span(pa[...,1])-span(pb[...,1]))+abs(span(pa[...,3])-span(pr[...,3]))).max((1,2));dis=(((wa!=wb)|(wa!=wr))&arr).any(1)
                if discover:
                    ran=min((c['query']+2)//3,n);seen=list(range(ran));rank=sorted(range(ran,n),key=lambda i:(-int(dis[i]),-score[i],i));idx=np.array(seen+rank[:max(0,c['query']-ran)],int)
                else:idx=np.arange(n)
                post[t+'priority']=score;post[t+'disagreed']=dis;post[t+'sel']=idx;selmap[k]=idx
                for i in idx:
                    for u in range(2):
                        base=tuple(map(int,l['ky'][i]))+(int(l['ab'][i,u]),)
                        for a in ([-1]+[v for v in range(4) if v!=nom[i,u]] if arr[i,u] else [-1]):wanted.add(base+(a,))
        # All contingent choices are now bound to their own reached observation before completing any outcome.
        dump(d/'before_terminal.npz',post);terminal={}
        with gzip.open(d/'native_routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as ff:
            for ky in sorted(wanted):
                b,tr,rc=self.s.factorial_route(ky[0],ky[1:]);o,q,e=cache[ky[:-1]];assert len(rc)>=4 and [tr[j][0]+[tr[j][1]] for j in range(4)]==o[:4] and [v[1] for v in rc[:4]]==q and [v[2] for v in rc[:4]]==e
                if len(o)==5:assert tr[4][0]+[tr[4][1]]==o[4] and rc[4][1]==(o[4][9] if ky[-1]<0 else ky[-1])
                else:assert len(tr)==4 and ky[-1]==-1
                terminal[ky]=(b,len(tr));cost['native_terminal_steps']+=len(tr);ff.write(json.dumps([ky,b,tr,rc],separators=(',',':'))+'\n')
        data={};scores0={};cost['native_routes']=len(terminal)
        for k in K:
            l=L[k];sel=selmap[k];t=k+'_';bits=np.zeros((len(sel),2,5),np.int16);bill=0
            for j0,i in enumerate(sel):
                for u in range(2):
                    key=tuple(map(int,l['ky'][i]))+(int(l['ab'][i,u]),);ac=[-1 if not l['arr'][i,u] or a==l['nom'][i,u] else a for a in range(-1,4)]
                    bill+=sum(terminal[key+(a,)][1] for a in set(ac));bits[j0,u]=[terminal[key+(a,)][0] for a in ac]
            cost[k+'/purchased']+=len(sel);cost[k+'/full_steps']+=bill;g=l['g'][sel];cats=categories(bits,g);Y=util(cats);data[t+'bits']=bits;ix=np.arange(len(sel));acts={};vv={}
            for name in progs[k]:
                R=post[t+name+'_response'][sel]+1;u=all_pre[t+name+'_first'][sel];acts[name]=u;rr=R[ix,u];vv[name]=Y[ix,u,rr]
                for ii,a in enumerate(('reference_first','challenger_first')):vv[name+'/'+a]=Y[ix,ii,R[:,ii]]
            vv['reference']=Y[:,0,0];vv['challenger']=Y[:,1,0];vv['legacy_case']=np.where(l['case'][sel],vv['challenger'],vv['reference'])
            if valid:
                self.val[k+'/n']+=len(g)
                for m in MODES:
                    for tag,id0 in [('new','raw'),('old','ret')]:self.val[k+'/'+m+'/'+tag]+=int(vv[id0+'_'+m].sum())
            if ph=='trial':
                candidate='ret_live' if vv['ret_live'].sum()>0 else 'reference'
                if vv['raw_live'].sum()>vv[candidate].sum():candidate='raw_live'
                self.chosen[k]=candidate
            if ph=='blind':vv['selected']=vv[self.chosen[k]]
            scores0[k]={nm:int(y.sum()) for nm,y in vv.items()}
            if discover:
                D={nm:l[nm][sel] for nm in ('pre','obs','arr','nom','g')};self.mem[k].append(dict(**D,bits=bits,id=all_pre[t+'ids'][sel],second=all_pre[t+'second'][sel]))
        dump(d/'terminal_bits.npz',data);self.s.free(P);out=dict(section=section,cost=dict(cost),scores=scores0);save(d/'done.json',out)
        if valid and j%c['cycle']==c['cycle']-1:self.renew()
        return out
