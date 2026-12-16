from pathlib import Path
import sys,copy
ROOT=Path(__file__).resolve().parent;PREV=ROOT.parent/'intervention_accounts_v448';sys.path.insert(0,str(PREV))
import world448 as w
from world448 import np,rd,wr,dig,enc,hh,time,json,gzip,Counter,ProcessPoolExecutor
E=w.e;old=w.old; SEED=4491209;ST={'discovery':6100449000000,'active':6240449000000,'field':6390449000000};NW={'discovery':8,'active':4,'field':6}
def cases(i,ph,out,ct):
    tag={'discovery':'practice','active':'trial','field':'blind'}[ph];cfg=rd(E.old.ev.S4/'run1'/'start.json')['cfg'];cfg['seed']=SEED;cfg['starts'][tag]=ST[ph]
    S,lib,ip,early,late=E.old.ev.sameC((cfg,out/'world'),i,None);learn={k:E.old.ev.Learner(E.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:E.old.ev.oldmodel(i,k) for k in 'UT'}
    for wi in range(NW[ph]):
        zz=S.panel(tag,wi,84)[0]
        for k in 'UT':
            z=zz[k];ref=E.old.ev.V.public_rule(z,lib[k],ip[k])[0];args=(S,cfg,k,z,ref,tag,wi,early[k],late[k],E.Null());orig=E.Quiet(*args);boards=[old.Lab447(p,*args) for p in old.P0]
            rng=np.random.default_rng(SEED+i*96293+wi*491+int(k=='T')*1223+list(ST).index(ph)*2473)
            for h0 in rng.permutation(np.flatnonzero(z['reach']))[:20]:
                h=int(h0);r,pack=E.old.ordinary(orig,learn[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(r['failed'])
                if pack is None:continue
                bo,ep=pack;a,*rest=[tuple(map(int,v)) for v in r['opts']];b=next((v for v in rest if v[0]!=a[0]),None)
                if b is None:continue
                rules=sorted((a,b));j=E.Case(orig,r,ep,rules);ties=[];d=[]
                for t in (0,1):
                    ff,rr=j.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],ff['bit']]);d.append(j.confirm(t,3))
                if np.all(E.nn(np.array(d))==0):
                    ct['enrolled']+=1;src=dict(i=i,k=k,w=wi,h=h,root=int(r['rt']),g=r['g'],r=rules,ties=ties,original=E.reduced(bo),x=E.packx(bo,rules,r['g'],ties).tolist(),early_legal=np.asarray(orig.start(h)['legal'],bool).tolist())
                    yield src,[E.Case(z0,r,ep,rules) for z0 in boards]
                for z0 in (orig,*boards):old.clear(z0)
                for z0 in boards:z0.ctrl447.clear()
def digit(k):return divmod(int(k),4)
def catalogue(src):
    rules=src['r'];oldp=[sum((4 if j==0 else 1)*int(r[2] if (mask>>j)&1 else r[1]) for j,r in enumerate(rules)) for mask in range(4)]
    avail=np.array([all(t!=4 or src['early_legal'][x] for (t,_,_),x in zip(rules,digit(a))) for a in range(16)],bool);assert avail[oldp].all() and len(set(oldp))==4;return oldp,avail
class Plant:
    def __init__(self,j,s,F0):
        self.j,self.s=j,s;self.old,self.legal=catalogue(s);self.F=self.old[int(F0)];self.worlds={};self.g=s['g'];self.rules=s['r']
    def ctrl(self,t,p):
        p=int(p);assert self.legal[p]
        if p in self.old:return self.j.run(t,self.old.index(p))
        if p not in self.worlds:
            z=copy.copy(self.j);z.rules=[(int(r[0]),int(r[1]),int(op)) for r,op in zip(self.rules,digit(p))];z.cache={};self.worlds[p]=z
        return self.worlds[p].run(t,3)
    def trial(self,t,acts):
        ctr={int(a):self.ctrl(t,a) for a in sorted(set([self.F,*acts]))};ref=self.j.ref(t);return ref,ctr
def compact_receipt(ref,rr):
    # Lossless for public actions, states and external result. Native executions precede compression.
    ids={};order={};record=[]
    for a,cr in rr.items():
        x=[int(cr['bit']),cr['sub'],cr['tr']];key=enc(x)
        if key not in ids:ids[key]=len(record);record.append(x)
        order[a]=ids[key]
    return [ref,order,record]
def unpack(pack):
    ref,m,r=pack
    return ref,{int(a):dict(bit=r[i][0],sub=r[i][1],tr=r[i][2]) for a,i in m.items()}
def dy(ref,rr,g,F,p):return old.effect(rr[p]['bit'],ref['bit'],g)-old.effect(rr[F]['bit'],ref['bit'],g)
def price(ref,rr,F,p):return int(ref['steps']+len(rr[F]['sub'])+(len(rr[p]['sub']) if p!=F else 0))
# The outcomes are deliberately not included in the public process channel; drop the final timely/intact bit.
def process(a,b,rules):
    x,y=a['tr'],b['tr'];out=[len(y)-len(x),sum(v!=w for v,w in zip(a['sub'],b['sub'])),sum(u[2]!=v[2] for u,v in zip(x,y))]
    for tm,_,_ in rules:
        for lag in (1,3):
            j=tm+lag;xx=j<len(x);yy=j<len(y);out.extend([int(xx),int(yy)])
            out.extend([int(k)-int(i) for i,k in zip(x[j][0][1:8],y[j][0][1:8])] if xx and yy else [0]*7)
    return np.asarray(out,'i2')
def feat(rules,F,olds,legal,g):
    row=[]
    for p in range(16):
        a,b=digit(p);f0,f1=digit(F);s0,d0=rules[0][1:];s1,d1=rules[1][1:]
        oh=np.eye(4,dtype='f4');row.append(np.r_[oh[a],oh[b],oh[f0],oh[f1],oh[s0],oh[s1],a==f0,b==f1,a==s0,b==s1,a==d0,b==d1,p in olds,p==F,rules[0][0]/14,rules[1][0]/14,int(g)&1,int(bool(int(g)&2)),legal[p]])
    return np.array(row,'f4')
def begin(ph,files):
    o=ROOT/ph;o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),start=ST[ph],seed=SEED,windows=NW[ph],files={s:dig(ROOT/s) for s in files}));return o
def shard(o,i,rows,ct):
    path=o/('data_%d.npz'%i);np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]});rec=dict(i=i,n=len(rows),counts=ct,data=dig(path),raw=dig(o/('raw_%d.jsonl.gz'%i)));wr(o/('exit_%d.json'%i),rec);return rec
def done(ph,res):
    wr(ROOT/ph/'done.json',dict(utc=time.time(),shards=res));print(enc([(v['i'],v['n']) for v in res]),flush=True)
def read(ph,keys):
    o=ROOT/ph;chunks=[]
    for rec in rd(o/'done.json')['shards']:
        f=o/('data_%d.npz'%rec['i']);assert dig(f)==rec['data']
        with np.load(f) as x:chunks.append({k:x[k] for k in keys})
    return {k:np.concatenate([x[k] for x in chunks]) for k in keys}
