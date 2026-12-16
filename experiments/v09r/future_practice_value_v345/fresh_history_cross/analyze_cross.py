from pathlib import Path
import gzip,json,sys,hashlib
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
D=Path(__file__).resolve().parent;E=D.parent;sys.path.insert(0,str(E));import analyze345 as a
import numpy as np
C=a.rd(D/'contract.json');R0=D/'run1';R=D/'run2'
def analyze(i):
    outs=defaultdict(dict);opens={};first={};qs={};phys=defaultdict(Counter);beforejudge=False;end=None;frames={}
    for l in chain(a.stream(R0/f'{i}.jsonl.gz'),a.stream(R/f'{i}.jsonl.gz')):
        ev=l['ev'];r=l.get('r')
        if ev=='pre':assert r not in outs;first[r]=l['b1']
        elif ev=='nominate':
            assert set(outs[r])=={None,first[r]};qs[r]=l
        elif ev=='sealed_queries':
            assert len(qs)==l['eligible'] and len(first)==l['n'];beforejudge=True
        elif ev=='end':end=l
        elif ev=='path':
            a.audit_path(l);b=l['rc']['b'];ph=l['phase'];tr=l['tr'];assert b not in outs[r]
            if ph=='query':
                assert r in first
                if b not in (None,first[r]):assert r in qs
                else:frames[r,b]=a.response(tr)
            if ph=='judge':assert beforejudge
            outs[r][b]=l['z'],len(tr);opens[r]=(l['rc']['x'],l['rc']['k']);phys[ph].update(episodes=1,steps=len(tr))
    assert end and sum(phys.values(),Counter())==end['cost']
    banks={k:a.data((R if k=='judge' else R0)/f'{i}_{k}.npz') for k in C['banks']};assert len(outs)==sum(len(v['rr']) for v in banks.values())
    scores={};models={};yys={}
    for key,v in banks.items():
        if key=='query':continue
        z,y,u,h=a.school(v,outs);scores[key]=(u,h);yys[key]=(z,y)
        if key!='judge':
            mat=[];be=[]
            for b in range(4):
                ix=v['k']!=b;x=v['phi'][ix];g=a.cfg['ridge']*np.eye(x.shape[1])+x.T@x;rhs=x.T@(a.table[z[ix],y[ix,b]]-v['q'][ix,b]);mat.append(np.linalg.inv(g));be.append(np.linalg.solve(g,rhs))
            models[key]=np.stack(mat),np.stack(be);stored=a.data(R0/f'{i}_{key}_head.npz');a.close(models[key][0],stored['P']);a.close(models[key][1],stored['beta'])
    query=banks['query'];rows={int(r):n for n,r in enumerate(query['rr'])};xx=[];ss=[]
    for r,l in qs.items():
        b1=first[r];j=rows[r];z,y=[outs[r][b][0] for b in (None,b1)]
        assert a.eligible(z,y) and z==l['z'] and y==l['y1']
        xx.append(np.r_[query['X'][j],np.eye(4,dtype='f')[[b1,z,y]].reshape(-1)])
        ss.append(np.column_stack((frames[r,None],frames[r,b1])))
    pp=[]
    for start in range(0,len(xx),192):pp.extend(a.netscores(i,'F',np.stack(xx[start:start+192]),np.stack(ss[start:start+192]))[1])
    a.close(pp,[l['py'] for l in qs.values()])
    tot=defaultdict(Counter);rng=np.random.default_rng((C['seed']+i)*71)
    for r,l in qs.items():
        j=rows[r];alt=l['alt'];b1=first[r];z=l['z'];y=l['y1'];py=np.array(l['py']);gs=a.eligible(z,y);assert l['u']==int(rng.choice(alt))
        _,fb,fg=max((sum(py[b,yy] for yy in range(4) if a.reward(z,yy,g)==1),-b,-g) for b in alt for g in gs);assert -fb==l['immediate']
        x=query['phi'][j];q=query['q'][j]
        for side,(mat,coef) in models.items():
            P=mat.copy();be=coef.copy();a.up(P,be,x,q,b1,z,y,1.);v=l['fit'][side];truth={};measured={};harm={};nchanged={}
            codes={x:a.matrix(vv['q'],vv['phi'],be,vv['k']).argmax(1) for x,vv in banks.items() if x!='query'}
            for b in alt:
                yy=outs[r][b][0];expected={x:0. for x in ('left','right')}
                for yi in range(4):
                    new=be.copy();v0=P[b]@x;new[b]+=v0[:,None]/(1+x@v0)*(a.table[z,yi]-q[b]-x@be[b])
                    for bn,prev in codes.items():
                        if bn=='judge' and yi!=yy:continue
                        vv=banks[bn];u,hh=scores[bn];ii=np.arange(len(prev));nxt=a.matrix(vv['q'],vv['phi'],new,vv['k']).argmax(1);dd=int((u[ii,nxt]-u[ii,prev]).sum())
                        if bn=='judge':truth[b]=dd;harm[b]=int((hh[ii,nxt]-hh[ii,prev]).sum());nchanged[b]=int((nxt!=prev).sum())
                        else:
                            typ='same' if bn==side else 'other';expected[bn]+=py[b,yi]*dd
                            if yi==yy:measured[typ,b]=dd
                for bn,vx in expected.items():a.close(vx,v['same' if bn==side else 'other']['values'][alt.index(b)])
            choices=dict(same=v['same']['b'],other=v['other']['b'],F=l['immediate'],U=l['u'])
            for k,b in choices.items():
                if k in ('same','other'):
                    va=v[k]['values'];assert b==(alt[0] if va[0]>va[1] else alt[1] if va[1]>va[0] else l['immediate'])
                t=dict(n=1,W=len(codes['judge']),delta=truth[b],harm_delta=harm[b],rescue_delta=truth[b]+harm[b],switches=nchanged[b],positive=truth[b]>0,negative=truth[b]<0,zero=truth[b]==0,seen_fit=measured['same',b],seen_other=measured['other',b])
                tot[k].update(t);tot[side+'/'+k].update(t)
            for base in ('same','F','U'):
                l0=choices['other'];r0=choices[base];d=truth[l0]-truth[r0];t=dict(n=1,diff=l0!=r0,better=d>0,worse=d<0,tie=d==0,delta=d)
                tot['vs/'+base].update(t);tot[side+'/vs/'+base].update(t)
            tot['opportunity'].update(n=1,distinguishable=truth[alt[0]]!=truth[alt[1]],best=max(truth.values()),worst=min(truth.values()))
    return dict(i=i,world=end['world'],unique_queries=len(qs),cost=end['cost'],stats=tot,physical=phys)
def main():
    native=a.rd(R/'exit.json');assert native['complete'] and not a.rd(R0/'exit.json')['complete']
    for run in (R0,R):assert all(hashlib.sha256((a.ROOT/s).read_bytes()).hexdigest()==h for s,h in a.rd(run/'start.json')['pins'].items())
    with ProcessPoolExecutor(max_workers=C['workers']) as ex:ss=list(ex.map(analyze,C['sources']))
    total=defaultdict(Counter)
    for s in ss:
        for k,d in s['stats'].items():total[k].update(d)
    assert sum((Counter(s['cost']) for s in ss),Counter())==native['cost']
    a.save(D/'results.json',dict(native=native,unique_eligible=sum(s['unique_queries'] for s in ss),pooled=total,sources=ss));print('audited crossed archive comparison',total['vs/same'],flush=True)
if __name__=='__main__':main()
