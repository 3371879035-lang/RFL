from arena449 import *
from net449 import Agent,KZ,S,M,N,BUD,sgn
from learner448 import Planner as OldNet
from stop449 import StopHead,inputs
ARMS=('self','ordinary','ordinary_fixed','ordinary_same_count','yoked_end','yoked_unread','gate3_same','best_fixed_same','learned_gate_same','adopted_gate_same','direct','four_self','four_ordinary','prior_self','original448','keep')
def permitted(valid,olds,four):
    if not four:return valid.copy()
    mask=np.zeros(16,bool);mask[olds]=True;return valid&mask
def ranked(w,H,legal):
    mu=(w@H.mu).copy();mu[~legal]=-np.inf;mu[H.F]=-np.inf;return int(np.argmax(mu))
def claim(H,w,q,b,L,route='full',fixed=0):
    like=H.like(q,route);pm=w@like;ws=(w[:,None]*like/pm).T if route!='unread' else np.repeat(w[None],len(pm),axis=0);val,acts,depth=H.utility(ws,b+H.c[q],L,fixed)
    # Quote before purchase for every possible real step price, not only the estimated price.
    le=H.dv[:,q,:];we=(w[:,None]*le/(w@le)).T;joined=np.concatenate([ws,w[None],we]);gp=(joined@H.base).reshape(-1,4,N);fee=np.arange(43)[:,None,None];off=np.maximum(0,1-(b+fee+np.arange(1,5)[:,None]*H.c)/BUD)
    vv=gp[:,None,:,:]*off[None,:,:,:];vv[:,:,:,~L]=-1e6;vv[:,:,:,H.F]=-1e6
    if fixed:vv[:,:,np.arange(1,5)!=fixed,:]=-1e6
    vv=vv.reshape(len(joined),43,-1);ax=vv.argmax(-1);byprice=np.where(vv.max(-1)>0,ax%N,H.F).astype('u1')
    strval,rec,_=H.utility(np.eye(M),b,L,fixed)
    g=w[:,None]*w[None,:]*(np.not_equal.outer(rec,rec));idx=np.unravel_index(np.argmax(g),g.shape);i,j=idx
    return dict(prob=pm,modes=[int(i),int(j)],different=bool(g[i,j]>0),claimed=like[[i,j]],recommend=[int(rec[i]),int(rec[j])],prior=w,nom_if=acts,nom_by_real_price=byprice[:len(pm)],unread_by_real_price=byprice[len(pm)],terminal_by_real_price=byprice[len(pm)+1:],fee=float(H.c[q]),conditional_value=val)
class Desk:
    def __init__(self,g,note,ct):
        self.g=g;self.note=note;self.ct=ct;self.memo={}
    def buy(self,t,p):
        k=(int(t),int(p))
        if k not in self.memo:
            g=self.g;ref,rr=g.trial(t,[p]);F=g.F
            self.memo[k]=(dy(ref,rr,g.g,F,p),process(rr[F],rr[p],g.rules),price(ref,rr,F,p))
            self.note('receipt449',[t,p,compact_receipt(ref,rr)]);self.ct['unique_paired_steps']+=self.memo[k][2]
        return self.memo[k]
def policy(d,H,arm,rng,source=None,explore=False,teacher=None):
    G=d.g;F=G.F;w0=H.w.copy();w=w0.copy();legal=permitted(G.legal,G.old,arm.startswith('four'));spent=0;hs=[];tests=[];pk=[];gd=[];rev=[];shared_gate=arm in ('gate3_same','best_fixed_same','learned_gate_same','adopted_gate_same');forced=arm in ('ordinary_fixed','gate3_same','best_fixed_same');yoked=arm.startswith('yoked') or shared_gate;fixed=3 if arm=='ordinary_fixed' else 0
    initial=w@H.yv.reshape(M,-1);tbase=100
    for step in range(2):
        est,nom0,v0,uq=H.scout(w,spent,legal,'full',arm in ('ordinary','ordinary_fixed','four_ordinary'),fixed)
        action=est;toss=False
        if arm in ('direct','keep'):action=None
        if arm=='ordinary_fixed':action=ranked(w,H,legal) if nom0==F else nom0
        if arm=='ordinary_same_count':action=(ranked(w,H,legal) if nom0==F else nom0) if step<len(source[0]) else None
        if yoked:action=source[0][step] if step<len(source[0]) else None
        if explore and rng.random()<.20:
            action=int(rng.choice(np.flatnonzero(legal&(np.arange(N)!=F))));toss=True
        d.note('choose449',[arm,step,nom0,v0,uq,action,spent,toss])
        if action is None:break
        q=int(action);t=tbase+step;how='end' if arm=='yoked_end' else 'unread' if arm=='yoked_unread' else 'full';ce=claim(H,w,q,spent,legal,how,fixed);d.note('sign449',[arm,t,q,ce])
        delta,proc,fee=d.buy(t,q);sym=H.symbol(proc,delta);nxt=H.update(w,q,sym,how);_,after,_=H.utility(nxt,spent+fee,legal,fixed)
        assert ce['nom_by_real_price'][sym%5 if how=='end' else sym,fee]==after[0]
        d.note('read449',[arm,t,q,int(delta),int(sym),fee,int(after[0]),nxt]);i,j=ce['modes'];rev.append(bool(ce['different'] and ((w[i]>=w[j])!=(nxt[i]>=nxt[j]))));pk.append([float((w@H.dv[:,q,:])[2]),float((w@H.dv[:,q,:])[3:].sum()),int(delta),int(sym),float(ce['different']),int(nom0),int(after[0])])
        tests.append(q);hs.append((q,proc,delta));w=nxt;spent+=fee
    wprep=w.copy();pre_gate=w@H.yv.reshape(M,-1);searchcost=spent;_,a,k=H.utility(w,spent,legal,fixed);nom=int(a[0])
    if arm=='keep':nom=F
    if shared_gate:nom=source[1]
    if explore and rng.random()<.12:nom=int(rng.choice(np.flatnonzero(legal&(np.arange(N)!=F))))
    d.note('nom449',[arm,nom,spent,tests,pre_gate]);total=0
    if nom!=F:
        for j in range(4):
            cap=teacher.lock['fixed'] if arm=='best_fixed_same' or arm=='adopted_gate_same' else 3
            k=(cap-j if j<cap else 0) if forced or (arm=='adopted_gate_same' and not teacher.lock['selection']['adopted']) else (max(1,H.gate(w,nom,spent,total,4-j)) if j==0 else H.gate(w,nom,spent,total,4-j))
            if (arm=='learned_gate_same' or (arm=='adopted_gate_same' and teacher.lock['selection']['adopted'])) and j>0:
                gain=teacher.gain(j,inputs(H,w,nom,spent,j,gd,hs[-1][1]));k=int(gain>0);d.note('learned_stop449',[arm,j,gain,k])
            d.note('commit449',[arm,nom,130+j,total,k,spent,w@H.dv[:,nom,:],float(w@H.mu[:,nom])])
            if not k:break
            t=130+j;delta,proc,fee=d.buy(t,nom);sym=H.symbol(proc,delta);d.note('commitread449',[arm,t,nom,delta,sym,fee]);hs.append((nom,proc,delta));total+=int(delta);gd.append(int(delta));spent+=fee
            # Confirmation is never a synthetic rollout. Only the changed evidence channel is ablated in scouting.
            w=H.update(w,nom,sym,'full')
    fin=nom if total>0 else F;d.note('seal449',[arm,nom,fin,tests,gd,spent])
    assert spent<=BUD and len(hs)<=6
    return dict(nom=nom,fin=fin,ns=len(tests),ng=len(gd),cost=spent,cs=searchcost,q=tests+[-1]*(2-len(tests)),gout=gd+[9]*(4-len(gd)),flips=sum(rev),p0=initial.reshape(N,5),ps=pre_gate.reshape(N,5),pend=(w@H.yv.reshape(M,-1)).reshape(N,5),prepaid=pk,history=hs,wprep=wprep)
def legacy449(j,s,v,d,oldnet,hold):
    g=d.g;F=g.F;H=oldnet.context(v['X'],int(v['F']));q,c=oldnet.choose(H,hold,'design',None);cert=oldnet.sign(H,q,c);d.note('legacy_question',[q,c,hold,cert]);zz=w.obs(j,100,w.P[q]);ss=int(w.witness(zz,s['r'],s['g'],[q])[0,c]);spent=w.costs(zz);wp,ix=oldnet.update(H,q,c,ss);nom=g.old[ix];ds=[];cs=spent
    d.note('legacy_read',[ss,nom,zz]);d.note('nom449',['original448',nom,spent,[q],[]])
    if nom!=F:
        for t in (130,131,132):
            u,p,fee=d.buy(t,nom);ds.append(u);spent+=fee;d.note('commitread449',['original448',t,nom,u,-1,fee])
    fin=nom if sum(ds)>0 else F;d.note('seal449',['original448',nom,fin,[q],ds,spent]);empty=np.zeros((N,5));return dict(nom=nom,fin=fin,ns=1,ng=len(ds),cost=spent,cs=cs,q=[-2,-1],gout=ds+[9]*(4-len(ds)),flips=0,p0=empty,ps=empty,pend=empty)
def simulate(arg):
    i,ph=arg;o=ROOT/ph;live=ph=='active';ct=Counter();rows=[];tools=old.tools447();net=Agent('prior' if live else 'learned');prior=Agent('prior') if not live else None;oldnet=OldNet('round_b') if not live else None;teacher=StopHead() if not live else None;rng=np.random.default_rng(449269+i*3299+int(live)*199)
    with gzip.open(o/('raw_%d.jsonl.gz'%i),'xt',encoding='utf8',compresslevel=1) as out:
        def note(k,v):out.write(enc([k,v])+'\n')
        for s,boards in cases(i,ph,o,ct):
            note('case449',s);pairs,common=old.inherited(s,boards,tools,note,ct)
            for b,(j,lan) in enumerate(pairs):
                v=lan[1];note('admit449',[b,w.admission(v),common])
                if not v['g']:continue
                ct['eligible']+=1;g=Plant(j,s,v['F']);F=g.F;A=feat(g.rules,F,g.old,g.legal,g.g);H=net.begin(v['X'],A,F,g.legal);desk=Desk(g,note,ct);res=[];src=None
                for arm in (('self',) if live else ARMS):
                    if arm=='original448':r=legacy449(j,s,v,desk,oldnet,int(rng.choice(w.EDGE)))
                    else:r=policy(desk,prior.begin(v['X'],A,F,g.legal) if arm=='prior_self' else H,arm,rng,src,live,teacher)
                    if arm=='self':src=(r['q'][:r['ns']],r['nom'])
                    res.append(r)
                # These are training or external test readouts only, unavailable to the case.
                if live:
                    ac=res[0]['nom'];cf_d=np.zeros(4,'i1');cf_c=np.zeros(4,'i2');cf_x=np.zeros((3,33),'f4')
                    if ac!=F:
                        wp=res[0]['wprep'];spent=res[0]['cs']
                        for z in range(4):
                            was_paid=(130+z,ac) in desk.memo;du,proc,pc=desk.buy(130+z,ac);cf_d[z]=du;cf_c[z]=pc;spent+=pc;wp=H.update(wp,ac,H.symbol(proc,du),'full')
                            if z<3:cf_x[z]=inputs(H,wp,ac,spent,z+1,cf_d[:z+1],proc)
                            if not was_paid:ct['post_seal_teaching_steps']+=pc
                            note('teach449',[z,ac,du,pc,was_paid])
                valid=np.flatnonzero(g.legal);opts=valid[valid!=F];tq=rng.choice(opts,4 if live else 2,replace=len(opts)<(4 if live else 2));tp=[];td=[];tc=[]
                for z,a0 in enumerate(tq):
                    a=int(a0);u,p,fee=desk.buy(170+z,a);tp.append(p);td.append(u);tc.append(fee);note('held449',[170+z,a,u,fee])
                Y=[]
                for t in range(270,270+(16 if live else 32)):
                    ref,rr=g.trial(t,valid);note('normal449',[b,t,compact_receipt(ref,rr)]);dv=np.zeros(16,'i1')
                    for a in valid:dv[a]=dy(ref,rr,g.g,F,int(a))
                    Y.append(dv);ct['normal_application_steps']+=ref['steps']+sum(len(u['sub']) for u in rr.values());ct['normal_program_runs']+=len(rr)
                row=dict(rt=s['root'],b=b,k=s['k'],X=v['X'],A=A,F=F,legacy=g.old,valid=g.legal,Y=Y,tq=tq,tp=tp,td=td,tc=tc)
                if live:row.update(cf_d=cf_d,cf_c=cf_c,cf_x=cf_x)
                for k in ('nom','fin','ns','ng','cost','cs','q','gout','flips','p0','ps','pend'):row[k]=np.stack([r[k] for r in res])
                hr=res[0]['history'];row['nh']=len(hr);hq=np.full(6,-1);hd=np.zeros(6,'i1');hp=np.zeros((6,39),'i2')
                for m,(q,p,dlt) in enumerate(hr):hq[m]=q;hp[m]=p;hd[m]=dlt
                row.update(hq=hq,hd=hd,hp=hp);rows.append(row)
            note('end449',s['root'])
    return shard(o,i,rows,ct)
if __name__=='__main__':
    ph=sys.argv[1];assert ph in ('active','field')
    begin(ph,['PROTOCOL.md','MODEL.md','PRACTICE_VALUE.md','arena449.py','net449.py','practice449.py','stop449.py','prior/lock.json']+(['learned/lock.json','stop_head/lock.json','active/done.json'] if ph=='field' else []))
    with ProcessPoolExecutor(8) as ex:r=list(ex.map(simulate,[(i,ph) for i in range(8)]))
    done(ph,r)
