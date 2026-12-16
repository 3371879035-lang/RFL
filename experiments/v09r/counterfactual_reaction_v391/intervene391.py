"""The proposed split, path crossing and two literal response hypotheses are fixed before buying terminal outcomes."""
from field391 import *
from scope_rule391 import rules,walk,effective,responses,learn,export
from program391 import PRE_NAMES
from concurrent.futures import ProcessPoolExecutor
import argparse,time
def key0(a,nom):return -1 if a==nom else a
def supp(args):
    i,src,c,r,w=args;B.setup_cpu();torch.set_num_threads(1);study=Study391(i,c,r);s=study.s;d=s.d;old=src/str(i);f=read(old/'frozen.json');ad=read(old/'adopt.json');raw={k:Program.load(f[k]['current_live']) for k in K};ret={k:Program.load(f[k]['retained_live']) for k in K};R={k:rules(raw[k]) for k in K};hist={k:{} for k in K};save(d/'generated_hypotheses.json',R);cost=Counter();sc=defaultdict(Counter);patterns=defaultdict(Counter);choice={};project={};samples={}
    for ph,ct in [('practice',2 if w else 6),('trial',1),('blind',1 if w else 2)]:
        train=ph=='practice';held=ph=='blind'
        for j in range(ct):
            zset,P,cc=s.public_sites(ph,j);dd=d/f'{j:03}_{ph}';cost[ph+'/screened']+=cc['screened'];start={};tables={};meta={};rngs={};plan=[];preg={};trace={};ctx={};ordinary={};wanted=set()
            for zz,k in enumerate(K):
                z=zset[k];g=z['g'];n=len(g);ab,fr,pre=study.candidates(k,z);b,cand=ab.T;md=raw[k];first=md.start(pre[:,0])[0];ma=np.zeros(n,int) if ad[k]=='reference' else (ret[k] if ad[k]=='ret_live' else md).start(pre[:,0])[0]
                rng=np.random.default_rng(study.c['lottery']+i*397+j*1009+zz*541+{'practice':19,'trial':811,'blind':1147}[ph]);rngs[k]=rng
                scout=rng.permutation(n)[:(18 if w else 36)] if ph!='trial' else np.empty(0,int);S=set(map(int,scout));oi=np.empty(0,int) if train else np.arange(n);t=k+'_'
                for nm,v in dict(root=z['ids'],ky=z['ky'],g=g,ab=ab,pre=pre,allow=z['allow'],first=first,main_first=ma,case=fr,scout=scout,ordinary=oi).items():start[t+nm]=np.asarray(v)
                # All extra experiments use a bona fide new first request, not a fabricated future observation.
                _,pb,pr,_=study.f.md[k].forward(z['t'],g);ii=np.arange(n);pr[ii,z['nom']]=np.eye(4);pp=pb[:,None,:,None]*pr;bb=np.arange(4)[None,None,:,None];last=np.arange(4)[None,None,None,:];gain=((last&~bb)&g[:,None,None,None])!=0;loss=(bb&~last)!=0;V=np.stack([(pp*(gain&~loss)).sum((2,3)),(pp*loss).sum((2,3)),(pp*(gain&loss)).sum((2,3))],-1);V=np.concatenate((np.zeros((n,1,3)),V),1)
                items=[]
                for h in sorted(S|set(map(int,oi))):
                    actions={int(ab[h,first[h]]),int(ab[h,ma[h]]),int(b[h])} if not train else set()
                    if h in S:actions|={-1,*map(int,np.flatnonzero(z['allow'][h]))}
                    for a in sorted(actions):
                        q=b[h]
                        if a==q:vec=pre[h,0]
                        elif a==cand[h]:vec=pre[h,1]
                        else:
                            ww=V[h,np.array([q,a])+1].reshape(1,2,3)
                            vec=prefeatures(np.asarray(z['O'][h:h+1]),np.asarray(z['Q'][h:h+1]),np.asarray(z['A'][h:h+1]),g[h:h+1],b[h:h+1],np.array([a]),np.array([False]),ww)[0,1]
                        items.append((h,a,vec))
                tables[k]=(z,g,ab,pre,first,ma,scout,oi,items);start[t+'item_h']=np.asarray([v[0] for v in items],int);start[t+'item_a']=np.asarray([v[1] for v in items],int);start[t+'item_pre']=np.array([v[2] for v in items],np.float32).reshape(-1,len(PRE_NAMES))
            dump(dd/'before_any_probe.npz',start);save(dd/'evidence_before.json',{k:export(v) for k,v in hist.items()});scoped={}
            with gzip.open(dd/'new_observations.jsonl.gz','xt',encoding='utf8',compresslevel=1) as outf:
                for k in K:
                    z,g,ab,pre,first,ma,scout,oi,items=tables[k];md=raw[k];current={};rivals=R[k];gen=defaultdict(list)
                    for h,a,vec in items:
                        ky=tuple(map(int,z['ky'][h]))+(a,)
                        if ky not in trace:
                            o,q,e=s.open_prefix(ky[0],ky[1:]);trace[ky]=o,q,e;cost[ph+'/preview_steps']+=len(q);outf.write(json.dumps([ky,o,q,e],separators=(',',':'))+'\n')
                        o,q,e=trace[ky];assert o[:4]==z['O'][h] and len(q)==4
                        if len(o)==5:
                            nm=o[4][9];obs=livefeatures(o[3],o[4],q[3],e[3]);xx=np.r_[vec,obs];path=walk(md,xx);orig=int(md.respond(vec[None],obs[None],np.array([True]),np.array([nm]))[0][0]);rv=int(ret[k].respond(vec[None],obs[None],np.array([True]),np.array([nm]))[0][0])
                        else:nm=-1;obs=np.zeros(len(LIVE_NAMES),np.float32);path={};orig=rv=-1
                        item=dict(key=ky,orig=orig,ret=rv,nom=nm,reach=len(o)==5,path=path,last=obs[9:18],exe=e[-1]);current[h,a]=item;gen[h].append(a)
                    ctx[k]=current
                    def pathkey(h,a,r4):
                        it=current[h,a];return it['key']+(key0(r4,it['nom']) if it['reach'] else -1,)
                    def target(h,a,r4):wanted.add(pathkey(h,a,r4))
                    od=[];prng=rngs[k]
                    for h0 in oi:
                        h=int(h0);a=int(ab[h,first[h]]);ar=int(ab[h,ma[h]]);b=int(ab[h,0]);it=current[h,a];act,v,side=responses(it['path'],it['orig'],it['nom'],rivals,hist[k]);main4=-1 if ad[k]=='reference' else current[h,ar]['ret' if ad[k]=='ret_live' else 'orig'];pol=dict(raw=(a,act[0]),learned=(a,act[1]),pooled=(a,act[2]),child=(a,act[3]),main=(ar,main4),base=(b,-1))
                        if held:pol.update(selected=pol[choice[k]],project=pol[project[k]])
                        for aa,rr in pol.values():target(h,aa,rr)
                        od.append(dict(h=h,root=int(z['ids'][h]),v=v,side=side,plans=pol))
                    ordinary[k]=od;offers=[];co=Counter(scouted=len(scout))
                    for h0 in scout:
                        h=int(h0);grp=gen[h];best=None;cnt=Counter()
                        for ia,a in enumerate(grp):
                            L=current[h,a]
                            for b in grp[ia+1:]:
                                P2=current[h,b]
                                if not L['reach'] or not P2['reach']:continue
                                cnt['two_reached']+=1;inter=set(L['path'])&set(P2['path'])
                                for v in inter:
                                    if L['path'][v]==P2['path'][v]:continue
                                    if md.resp.nodes[v]['field']>=len(PRE_NAMES):cnt['cross_any_post']+=1
                                    if v not in rivals:continue
                                    cnt['cross_registered']+=1;hh=rivals[v];ra,rb=hh['a'],hh['b']
                                    if any(effective(ra,I['nom'])==effective(rb,I['nom']) for I in [L,P2]):continue
                                    cnt['cross_distinct']+=1;left,right=(a,b) if L['path'][v]==0 else (b,a);changed=int((L['last']!=P2['last']).sum());rank=(hh['floor'],-changed,prng.random())
                                    if best is None or rank>best[0]:best=rank,dict(k=k,h=h,root=int(z['ids'][h]),node=v,field=hh['observable'],kind=hh['kind'],cut=hh['cut'],early=[left,right],answers=[ra,rb],g=int(g[h]),ref=int(ab[h,0]),incoming=[current[h,x]['orig'] for x in (left,right)],pred=[hh['left_delta'],hh['right_delta']],changed_public=changed)
                        for tag in ('two_reached','cross_any_post','cross_registered','cross_distinct'):co[tag]+=bool(cnt[tag])
                        if best:offers.append(best)
                    chosen=sorted(offers,key=lambda v:v[0],reverse=True)[:(6 if w else 10)];co['purchased']+=len(chosen)
                    for _,zz in chosen:
                        plan.append(zz);h=zz['h'];target(h,zz['ref'],-1)
                        for a in zz['early']:
                            for x in zz['answers']:target(h,a,x)
                    scoped[k]=dict(co);cost.update({ph+'/'+k+'/'+v:int(n) for v,n in co.items()})
            save(dd/'tests_and_ordinary_before_terminal.json',dict(questions=plan,ordinary=ordinary,pool=scoped));native={}
            with gzip.open(dd/'native_routes.jsonl.gz','xt',encoding='utf8',compresslevel=1) as out:
                for ky in sorted(wanted):
                    b,tr,rc=s.factorial_route(ky[0],ky[1:]);o,q,e=trace[ky[:-1]];assert [v[1] for v in rc[:4]]==q and [v[2] for v in rc[:4]]==e and [v[0]+[v[1]] for v in tr[:4]]==o[:4]
                    if len(o)==5:assert tr[4][0]+[tr[4][1]]==o[4] and rc[4][1]==(o[4][9] if ky[-1]<0 else ky[-1])
                    native[ky]=(b,len(tr),rc[4][2] if len(rc)>4 else -1);out.write(json.dumps([ky,b,tr,rc],separators=(',',':'))+'\n');cost[ph+'/terminal_steps']+=len(tr)
            cost[ph+'/terminal_routes']+=len(native);actual=[]
            def result(k,h,a,r4):
                it=ctx[k][h,a];return native[it['key']+(key0(r4,it['nom']) if it['reach'] else -1,)]
            def Y(b,z,g):return -1 if b&~z else int(bool((z&~b)&g))
            for z in plan:
                k=z['k'];h=z['h'];gg=z['g'];v=z['node'];b=result(k,h,z['ref'],-1)[0];ends=[];dif=[];exes=[];amount=0
                for side,a in enumerate(z['early']):
                    pair=[result(k,h,a,r4) for r4 in z['answers']];ya,yb=[Y(b,u[0],gg) for u in pair];ends.append([u[0] for u in pair]);exes.append([u[2] for u in pair]);amount+=sum(u[1] for u in pair);dif.append((1 if side==0 else -1)*(ya-yb))
                    if train:learn(hist[k],v,side,z['incoming'][side],*z['answers'],ya,yb)
                dl,dr=dif;ev=dict(k=k,root=z['root'],node=v,base=b,ends=ends,execution=exes,d=dif);actual.append(ev);qq=patterns[ph+'/'+k];qq.update(n=1,both_positive=int(dl>0 and dr>0),both_negative=int(dl<0 and dr<0),left_better=int(dl>0),right_better=int(dr>0),left_worse=int(dl<0),right_worse=int(dr<0),both_zero=int(dl==dr==0),aggregate_positive=int(dl+dr>0),aggregate_negative=int(dl+dr<0),direction_sum=dl+dr,scope_over_always_left=dr,scope_over_always_right=dl,logical_four_steps=amount,both_execution_distinct=int(all(u[0]!=u[1] for u in exes)))
                key=k+'/'+('confirmed' if min(dif)>0 else 'reversed' if max(dif)<0 else 'counterexample' if min(dif)<0 else 'erased' if max(dif)==0 else 'one_direction');samples.setdefault(ph+'/'+key,dict(i=i,panel=j,hypothesis=z,facts=ev))
            save(dd/'test_feedback.json',actual);outdata={}
            for k,od in ordinary.items():
                if not od:continue
                z=tables[k][0];g=z['g'];ys=defaultdict(list);endbits=defaultdict(list);cmds=defaultdict(list);cov=0
                for rec in od:
                    h=rec['h'];base=result(k,h,*rec['plans']['base'])[0];cov+=int(rec['v']>=0)
                    for nm,(a,r4) in rec['plans'].items():
                        y=result(k,h,a,r4)[0];ys[nm].append(Y(base,y,int(g[h])));endbits[nm].append(y);cmds[nm].append((a,r4))
                for nm,li in ys.items():
                    a=np.array(li);delta=a-np.asarray(ys['raw']);changed=np.any(np.asarray(cmds[nm])!=np.asarray(cmds['raw']),axis=1);zz=sc[ph+'/'+k+'/'+nm];zz.update(n=len(a),covered=cov,net=int(a.sum()),rescued=int((a>0).sum()),harmed=int((a<0).sum()),changed=int(changed.sum()),better=int((delta>0).sum()),worse=int((delta<0).sum()),dnet=int(delta.sum()));outdata[k+'_'+nm]=np.array(endbits[nm])
                if ph=='trial':
                    choice[k]='learned' if sum(ys['learned'])>sum(ys['raw']) else 'raw';project[k]='learned' if sum(ys['learned'])>max(0,sum(ys['raw']),sum(ys['main'])) else 'main'
            dump(dd/'ordinary_final_bits.npz',outdata);s.free(P)
        if train:save(d/'learned_revisions.json',{k:export(v) for k,v in hist.items()})
        if ph=='trial':save(d/'whole_choice.json',dict(local=choice,project=project))
    obj=dict(cost=cost,tests=patterns,ordinary=sc,local=choice,project=project,examples=samples);save(d/'summary.json',obj);return obj
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;src=E/('wire1' if w else 'run1');assert read(src/'exit.json')['complete'];cfg=read(src/'start.json')['cfg'];cfg.update(phases=dict(practice=240,trial=240,blind=240) if w else dict(practice=600,trial=1200,blind=900),starts=dict(practice=1581000000,trial=1587000000,blind=1593000000) if w else dict(practice=1551000000,trial=1557000000,blind=1563000000),lottery=39198181 if w else 39197277);r=E/('intervene_wire1' if w else 'intervene1');r.mkdir();ok=False;tm=time.monotonic();save(r/'start.json',dict(cfg=cfg,pins=B.pin([E/'INTERVENTION.md',E/'scope_rule391.py',Path(__file__),E/'field391.py',src/'train_end.json'])));co=Counter();DD={v:defaultdict(Counter) for v in ('ordinary','tests')};ex={};select=Counter()
    try:
        with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as pool:
            for v in pool.map(supp,[(i,src,cfg,r,w) for i in cfg['sources']]):
                co.update(v['cost'])
                for nm,d in DD.items():
                    for k,x in v[nm].items():d[k].update(x)
                for nm in ('local','project'):
                    select.update(nm+'/'+k+'/'+val for k,val in v[nm].items())
                for k,z in v['examples'].items():ex.setdefault(k,z)
        save(r/'summary.json',dict(cost=co,**DD,choices=select,examples=ex));ok=True
    finally:save(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-tm))
if __name__=='__main__':main()
