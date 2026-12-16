"""Post-run mechanism diagnosis, V361b challenge practice only. No held/try terminal is used."""
import gzip,json
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from analyze361b import E,R,C,BUY,np,soft,read,weights,desc,independent_book,effect,neural,near

def verify(i):
    nn=weights(R/f'{i}_prior.pt')
    counts=defaultdict(Counter);info=Counter();per=[]
    b=None;W=None;bl=None
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            row=json.loads(ln);ev=row['ev']
            if ev=='open':
                # Explicitly drop other panels, including their sealed openings and labels.
                if row['ph']=='challenge':
                    bl=dict(row,index={r:j for j,r in enumerate(row['ids'])})
                else:bl=None
            elif bl is None:continue
            elif ev=='arrive':bl['arrival']=row
            elif ev=='challenge_seal':
                if b!=row['bout']:
                    b=row['bout'];tier=row['anchor']
                    with np.load(R/f'{i}_{b}_responses.npz') as ff:W={k:ff[k] for k in BUY}
                    if tier:
                        with np.load(E.parent/'practice_value_of_declines_v358'/'run1'/f'{i}_{tier}.npz') as z:P=z['actionL_inverse']
                    else:P=np.eye(69)/3
                bl['row']=row
                js,sel,a,x,q,m0=independent_book(row,bl);p=np.asarray(row['pre']);full=np.asarray(row['full'])
                d=desc(row,bl,js,q,p,np.maximum(0,(x*(x@P)).sum(1))**.5)
                sign=1-2*(p>0).astype(int);ctx=np.column_stack((d,full,full-p,sign,d*sign[:,None])).astype('f').astype('d')
                h,l=neural(ctx,nn);w=row['wave']
                near(soft(l+h@W['L'][w])[:,2],row['p_online'])
                bl.update(h=h,l=l,w=w,sg=sign,sel=sel,bases={},real={})
            elif ev=='path':
                j=bl['sel'][row['r']]
                if row['slot'] is None:bl['bases'][j]=row['z']
                else:
                    assert row['slot']==[1,bl['row']['offer'][j]]
                    g=bl['goal'][bl['index'][row['r']]]
                    bl['real'][j]=int(bl['sg'][j])*effect(bl['bases'][j],row['z'],g)
            elif ev=='experience_update':
                tickets=bl['row']['tickets'];w=bl['w'];h,l=bl['h'],bl['l']
                ui=np.array([t['U'] for t in tickets],int)
                y=np.array([bl['real'][j] for j in ui],int)
                size=np.array([len(t['group']) for t in tickets],int)
                if w>0:info.update(next_panels=1,distinct_next_uniform_pairs=len(ui),represented_pool=int(size.sum()))
                for k in BUY:
                    def decide(n,ix):
                        a=l[ix]+h[ix]@W[k][n]
                        return (a[:,2]>a[:,0]).astype(int)
                    # Only five updates have a subsequent uniform probe wave in the same bout.
                    if w<C['waves']-1:
                        ix=np.array([t[k] for t in tickets],int);out=np.array([bl['real'][j] for j in ix],int)
                        diff=decide(w+1,ix)-decide(w,ix);credit=out*diff
                        counts['fitted/'+k].update(n=len(ix),changed=int((diff!=0).sum()),better=int((credit>0).sum()),
                            worse=int((credit<0).sum()),net=int(credit.sum()))
                    if w>0:
                        # W[w] has seen only waves < w. Both alternatives read only these new roots' prefixes;
                        # membership and uniform tickets are independent of these arms' learned scores.
                        diff=decide(w,ui)-decide(w-1,ui);credit=y*diff
                        rr=dict(n=len(ui),changed=int((diff!=0).sum()),better=int((credit>0).sum()),
                            worse=int((credit<0).sum()),net=int(credit.sum()),weighted_n=int(size.sum()),
                            ht_net=int(size@credit))
                        counts['next_uniform/'+k].update(rr)
                        per.append(dict(bout=b,anchor=tier,trained_wave=w-1,probe_wave=w,arm=k,**rr))
                bl=None
    assert info['next_panels']==len(C['origins'])*(C['waves']-1)
    return dict(i=i,counts=counts,info=info,batches=per)
def main():
    assert read(R/'exit.json')['complete']
    with ProcessPoolExecutor(max_workers=8) as pool:rows=list(pool.map(verify,C['sources']))
    c=defaultdict(Counter);info=Counter()
    for r in rows:
        info.update(r['info'])
        for k,v in r['counts'].items():c[k].update(v)
    out=dict(purpose='Retrospective mechanism check. No fitting. Five prior-wave updates per bout, tested on the next wave uniform pre-outcome tickets; not the independent blind result and not per-item causal credit.',
        info=info,pooled=c,sources=rows)
    with (E/'probe_transfer.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
    print(json.dumps(dict(info=info,counts=c)))
if __name__=='__main__':main()
