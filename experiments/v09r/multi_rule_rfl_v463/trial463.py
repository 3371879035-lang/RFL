from arena463 import *
from brain463 import Brain,FEE,norm
import copy
from scipy.optimize import linear_sum_assignment

class Journal:
    def __init__(self,name):self.f=(HERE/(name+'_events.jsonl')).open('x',encoding='utf8');self.prev='';self.i=0
    def event(self,k,v):
        row=[self.i,self.prev,k,v];self.prev=dig(row);self.f.write(js(row)+'\n');self.f.flush();self.i+=1
    def close(self):self.f.close();return self.prev
class Actor:
    def __init__(self,B,x,m,mode='full'):
        self.B=B;self.x=x;self.mode=mode;self.b,self.c,self.active=B.enter(x,m,mode)
        self.initclaim=self.c;self.pl=B.plan(self.b,self.c,self.active,mode);self.wd=False;self.hist=[]
        self.entry=dict(plan=self.pl,claim=self.c,active=self.active,claim_p=B.strength(self.b,self.c) if self.c else None,
                        type_prior=self.b@B.I,belief_hash=dig(self.b))
    def question(self,t):
        if t==0:return self.pl['questions'][0] if self.pl['ask'] else None
        return self.pl['questions'][1] if self.hist and self.pl['follow'][self.hist[0]['s']] else None
    def accept(self,q,s):
        self.b,self.wd=self.B.update(self.b,q,s,self.c,self.active,self.wd)
        self.hist.append(dict(q=q,s=s,wd=self.wd,p=self.B.strength(self.b,self.c) if self.c else None,decision=self.decision()))
    def decision(self):return self.B.decision(self.b,self.B.allowed(self.mode),self.c[0] if self.wd else None)
    def finish(self):
        d=self.decision();new=self.B.memory(self.x,self.b,d,[h['q'] for h in self.hist],self.c,self.wd)
        return dict(entry=self.entry,reads=self.hist,dec=d,wd=self.wd,memory=new,paid=len(self.hist))
def physical(k,law,t,q,B):
    r,e=k;i,j,l=B.q[q];s=spec(r,e,2000+t,law,int(l))
    return symbol(w.rr(s,r,B.rules[i],True),w.rr(s,r,B.rules[j],True))
def matched(B,cases,log,label):
    st={};out={};rng=random.Random(w.seed('463/shuffle',label))
    for k,(o,m,law) in cases.items():
        x=context(o);a=Actor(B,x,m);st[k]=dict(read=a,sealed=copy.copy(a),shuffled=copy.copy(a),clear=Actor(B,x,None,'clear'))
        # Each fork owns its history; other fields are read-only until local replacement on accept.
        for s in st[k].values():s.hist=[]
        h=[dig(st[k][n].entry) for n in ('read','sealed','shuffled')];assert len(set(h))==1
        out[k]=dict(root=k[0],e=k[1],context=x,memory_in=m,admission=o,hashes=h,rounds=[])
    log.event('plans',[[k,{n:s.entry for n,s in v.items()}] for k,v in st.items()])
    for t in (0,1):
        orders={};groups={};paid={}
        for k,v in st.items():
            a,b,c=[v[n].question(t) for n in ('read','shuffled','clear')]
            common=a if a is not None else b
            assert a is None or b is None or a==b
            orders[k]=(a,b,c,common)
            if common is not None:groups.setdefault(common,[]).append(k)
        log.event('orders',[[k,z] for k,z in orders.items()])
        for k,(_,_,c,q) in orders.items():
            for j in {q,c}-{None}:paid[k,j]=physical(k,cases[k][2],t,j,B)
        donors={}
        for q,ks in groups.items():
            cost=[[rng.random()+10*(k[0]==l[0])+100*(k==l) for l in ks] for k in ks]
            _,idx=linear_sum_assignment(cost);donors.update({k:ks[j] for k,j in zip(ks,idx)})
        for k,(a,b,c,q) in orders.items():
            raw=paid.get((k,q));clr=paid.get((k,c));d=donors.get(k)
            if a is not None:st[k]['read'].accept(a,raw['symbol'])
            if b is not None:st[k]['shuffled'].accept(b,paid[d,b]['symbol'])
            if c is not None:st[k]['clear'].accept(c,clr['symbol'])
            out[k]['rounds'].append(dict(q=q,orders=[a,b,c],donor=d,raw=raw,clear_raw=clr,stratum=len(groups[q]) if q is not None else 0))
        log.event('received',[[k,r['rounds'][-1]] for k,r in out.items()])
    for k,v in st.items():
        zz={a:s.finish() for a,s in v.items()};assert not zz['sealed']['reads'] and zz['sealed']['dec']==zz['sealed']['entry']['plan']['pre']
        for a in ('read','sealed','shuffled'):zz[a]['paid']=sum(row['q'] is not None for row in out[k]['rounds'])
        out[k]['arms']=zz
    return out
def causal(B,split):
    log=Journal(split);cs={};laws={}
    for r in roots(split):
        laws[r]=schedule(r,'pair');cs[r,'1']=(obs(r,'1',laws[r][0],True,True),None,laws[r][0])
    data=matched(B,cs,log,split+'1');cs={}
    for r in roots(split):
        row=data[r,'1'];mem=row['arms']['read']['memory']
        for i,e in enumerate(('A','B'),1):
            o=obs(r,e,laws[r][i],False,True);assert o['frame']==row['admission']['frame'];cs[r,e]=(o,copy.deepcopy(mem),laws[r][i])
    keys=list(cs);random.Random(w.seed('mix',split)).shuffle(keys)
    data.update(matched(B,{k:cs[k] for k in keys},log,split+'transfer'))
    return dict(rows=list(data.values()),journal_end=log.close(),lock=sha('lock.json'))
def ordinary(B,x,mem,r,e,law,n,log):
    b,_,_=B.enter(x,mem);practice=[]
    for t in range(n):
        ix=np.argsort(-(b@B.U),kind='stable')[:2].tolist();log.event('ordinary_order',[r,e,t,ix])
        bits=[];steps=[]
        for k,a in enumerate(ix):
            z=roll(r,e,2600+2*t+k,law,B.rules[a],full=True);bits.append(z['bit']);steps.append(len(z['state']))
            b=norm(b*B.O[:,a,z['bit']])
        practice.append(dict(pair=ix,bits=bits,steps=steps))
    d=B.decision(b,B.allowed('full'));return dict(dec=d,paid=n,practice=practice,memory=B.memory(x,b,d,[],None,False))
def streams(B):
    log=Journal('stream');rows=[]
    for ix,r in enumerate(roots('stream')):
        rate=.225 if ix<12 else .40;ls=schedule(r,'s',7,rate)
        mem={n:None for n in ('read','ordinary','single','inherit','one','clear')}
        for e,law in enumerate(ls):
            o=obs(r,e,law,e==0,True);x=context(o);arms={};cache={}
            actors={n:Actor(B,x,m,'full' if n=='read' else n) for n,m in mem.items() if n!='ordinary'}
            log.event('plans',[r,e,{n:a.entry for n,a in actors.items()}])
            for t in (0,1):
                qs={n:a.question(t) for n,a in actors.items()};log.event('orders',[r,e,t,qs])
                for n,q in qs.items():
                    if q is not None:
                        if (t,q) not in cache:cache[t,q]=physical((r,e),law,t,q,B)
                        actors[n].accept(q,cache[t,q]['symbol'])
            for n,a in actors.items():arms[n]=a.finish()
            arms['ordinary']=ordinary(B,x,mem['ordinary'],r,e,law,arms['read']['paid'],log)
            arms['fixed']=dict(dec=B.fixed,paid=0);rows.append(dict(root=r,e=e,context=x,admission=o,arms=arms,
                                        receipts=[[t,q,rc] for (t,q),rc in cache.items()]))
            for n in mem:mem[n]=arms[n]['memory']
    return dict(rows=rows,journal_end=log.close(),lock=sha('lock.json'))
def seal(split,obj):
    put(split+'_commit.json',obj);put(split+'_seal.json',dict(commit=sha(split+'_commit.json'),lock=sha('lock.json'),events=sha(split+'_events.jsonl')))
def grade(split,B):
    if split in ('causal','stream'):
        for k in ('causal','stream'):assert sha(k+'_commit.json')==rd(k+'_seal.json')['commit']
    s=rd(split+'_seal.json');assert s['commit']==sha(split+'_commit.json') and s['lock']==sha('lock.json')
    rows=[]
    for item in rd(split+'_commit.json')['rows']:
        r,e=item['root'],item['e']
        if split=='stream':law=schedule(r,'s',7,.225 if r in roots('stream')[:12] else .4)[e]
        else:law=schedule(r,'pair')[('1','A','B').index(e)]
        bits=[]
        for t in range(8000,8032):
            sp=spec(r,e,t,law);bits.append([w.rr(sp,r,k,True)['bit'] for k in B.rules])
        rows.append(dict(root=r,e=e,bits=bits))
    put(split+'_grade.json',dict(seal=s,rows=rows,tape_start=8000))

