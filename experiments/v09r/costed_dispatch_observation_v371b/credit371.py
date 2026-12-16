"""Fixed final action repertoire test: was paid information allocated using correctly attached past feedback?"""
from read371 import *
from scipy.linalg import solve
def coeff(A,b):
    return solve(A+C['gate_ridge']*np.eye(len(A)),b,assume_a='pos',check_finite=False)
def gatehistory(root,k,source,waves,need):
    G=np.zeros((6,6));rhs=np.zeros((6,9));n=0;ans={-1:(np.zeros((6,9)),0.,0)}
    for b in range(waves):
        w=root/f'{b:03}_practice';f=load(w/'forecast.npz');x=load(w/'decided.npz');t=load(w/'terminal.npz')
        old=f[k+'_a0'];after=x[k+'_after'];sel=old!=after
        delta=(after.astype(int)-old.astype(int))*t['y'];D=delta[sel];z=f[k+'_g'][sel];eta=f[k+'_eta'][sel]
        n+=int(sel.sum());G+=z.T@z
        rhs[:,0]+=z.T@(D-eta)
        for salt in range(8):
            rand=np.random.default_rng(np.random.SeedSequence([3717213,source,K.index(k),b,salt]))
            rhs[:,1+salt]+=z.T@(rand.permutation(D)-eta)
        if b in need:
            ans[b]=(coeff(G,rhs),rhs[0,0]/(n+C['gate_ridge']),n)
    return ans
def allocate(g,coin,learned,matched):
    out=np.zeros(len(g),bool)
    for start in range(0,len(g),C['slate']):
        sl=slice(start,start+C['slate']);v=g[sl];l=learned[sl];order=np.lexsort((coin[sl],-v))
        take=order[:int(l.sum())] if matched else order[v[order]>C['charge_ticks']/C['outcome_ticks']][:len(v)//2]
        out[start+take]=True
    return out
def one(arg):
    waves,source=arg;root=R/str(source);report=root/f'{waves:03}_blind';last=read(root/f'{waves-1:03}_adopt.json')
    f=load(report/'forecast.npz');z=load(report/'decided.npz');y=load(report/'terminal.npz')['y'];s=load(report/'audit_only.npz')['notice'];pars=load(root/'frozen.npz');rows=[];examples=[]
    for k in K:
        versions={'live':last[k]['kept'],'proposal':waves-1}
        rhs=gatehistory(root,k,source,waves,set(versions.values()))
        for tag,b in versions.items():
            name=k+'_'+tag;w,constant,n=rhs[b];assert np.allclose(w[:,0],pars[name+'_gate'],rtol=0,atol=1e-10)
            freq=pars[name+'_freq'];m=f[name+'_m'];a=f[name+'_a'];a0=f[name+'_a0'];avg=f[name+'_avg'];B=f[name+'_b'];V=f[name+'_v'];eta=np.divide(V,B,out=np.zeros_like(V),where=B>0);spread=np.sqrt(((m-avg[:,None])**2)@freq)
            X=np.column_stack([np.ones(len(y)),eta,abs(avg),spread,B,np.where(f['goal']==1,1.,-1.)])
            gs=B[:,None]*np.clip(eta[:,None]+X@w,-1,1)
            assert np.allclose(gs[:,0],f[name+'_G'],atol=1e-10)
            heads=dict(real=gs[:,0],scalar=B*np.clip(eta+constant,-1,1),structural=V);heads.update({f'shuffled{j}':gs[:,j+1] for j in range(8)})
            learned=f[name+'_learned_ask'];dy=(a[np.arange(len(s)),s-3].astype(int)-a0.astype(int))*y
            for arm,g in heads.items():
                for matched in (False,True):
                    if arm=='real':mask=learned
                    else:mask=allocate(g,f['coin'],learned,matched)
                    if matched:assert mask.sum()==learned.sum()
                    gain=int(dy[mask].sum());asked=int(mask.sum());diff=int(np.count_nonzero(mask!=learned))
                    rows.append(dict(source=source,k=k,bundle=tag,trained_through=b,historical_switches=n,arm=arm,match=int(matched),reads=asked,assigned_differently=diff,better=int((dy[mask]>0).sum()),worse=int((dy[mask]<0).sum()),gain=gain,ticks=40*gain-asked))
                    if arm=='scalar' and matched:
                        for sign in (1,-1):
                            jj=np.flatnonzero(learned&(~mask)&(dy==sign))
                            if len(jj):
                                j=int(jj[0]);examples.append(dict(source=source,k=k,bundle=tag,past_switches=n,root=int(f['root'][j]),announcement=int(s[j]),actual_gain=sign,real_value=float(gs[j,0]),structural=float(V[j]),scalar_value=float(g[j]),if_not_read=int(a0[j]),after_read=int(a[j,s[j]-3])))
    return rows,examples
def main():
    waves=read(R/'training_end.json')['waves']
    with ProcessPoolExecutor(max_workers=8) as e:out=list(e.map(one,((waves,i) for i in C['sources'])))
    rows=sum((r for r,ex in out),[]);examples=sum((ex for _,ex in out),[])
    csvout(O/'credit_by_source.csv',rows);all={}
    for k in K:
        for tag in ('live','proposal'):
            for cond in (0,1):
                sel=[r for r in rows if (r['k'],r['bundle'],r['match'])==(k,tag,cond)];d={}
                for a in sorted({r['arm'] for r in sel}):
                    all_a=[r for r in sel if r['arm']==a];d[a]=dict(denom_cohorts=len(all_a),**{v:sum(o[v] for o in all_a) for v in ('historical_switches','reads','assigned_differently','better','worse','gain','ticks')})
                null=[d['shuffled'+str(j)]['gain'] for j in range(8)]
                all[k+'/'+tag+'/'+('same_count' if cond else 'priced')]=dict(arms=d,descriptive_shuffle_mean=float(np.mean(null)),descriptive_shuffle_range=[int(min(null)),int(max(null))])
    save(O/'credit.json',dict(tables=all,first_examples=examples[:12],gate_rebuilt_from_real_practice=True,simulation_calls_in_analysis=0))
if __name__=='__main__':main()
