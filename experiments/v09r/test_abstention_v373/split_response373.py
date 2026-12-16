"""Post-result diagnosis, not a deployment candidate. Cross the two actually deployed reading
masks with their two sealed contingent actions and two free actions. No unbought notice needed."""
from read373 import *

def one(args):
    i,w=args
    world=R/str(i);out=defaultdict(Counter)
    for n,phase,panel in [(j,'field',0) for j in range(w)]+[(w,'blind',j) for j in range(C['blind_panels'])]:
        folder=world/f'{n:03}_{phase}_{panel}'
        f=load(folder/'before.npz');m=load(folder/'actions.npz');s=m['notice'];raw=load(folder/'raw.npz')
        y=raw['y'];done=read(folder/'done.json')
        assert np.array_equal(raw['rows'],np.arange(len(f['root'])))
        for k in K:
            old=k+'_';new=k+'_reply_live_'
            base=f[old+'a0'].astype(int)
            for g,q in [('old',f[old+'inherit_ask']),('new',f[new+'ask'])]:
                idx=np.flatnonzero(q);assert np.all(s[idx]>=3)
                for u,unpaid in [('old',base),('new',f[new+'a0'].astype(int))]:
                    for v,paid in [('old',f[old+'a']),('new',f[new+'a'])]:
                        cmd=unpaid.copy();cmd[idx]=paid[idx,s[idx]-3]
                        delta=(cmd-base)*y
                        ticks=40*int(delta.sum())-len(idx)
                        if g==u==v:
                            tag=k+('_inherited' if g=='old' else '_reply_live')
                            assert np.array_equal(cmd,m[tag]) and ticks==done['metrics'][tag]['ticks']
                        out[f'{phase}/{k}/{g}/{u}/{v}'].update(gross=int(delta.sum()),reads=len(idx),ticks=ticks)
    return out

def main():
    w=read(R/'exit.json')['waves'];tot=defaultdict(Counter);by={}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i,rr in zip(C['sources'],pool.map(one,[(i,w) for i in C['sources']])):
            by[str(i)]=rr
            for k,c in rr.items():tot[k].update(c)
    parts={}
    for phase in ('field','blind'):
        for k in K:
            fn=lambda g,u,v:tot[f'{phase}/{k}/{g}/{u}/{v}']['ticks']
            gate=fn('new','old','old')-fn('old','old','old')
            free=fn('new','new','old')-fn('new','old','old')
            paid=fn('new','old','new')-fn('new','old','old')
            full=fn('new','new','new')-fn('old','old','old')
            assert gate+free+paid==full
            parts[phase+'/'+k]=dict(gate_only=gate,new_free_on_new_skips=free,new_response_on_new_paid=paid,total=full,units='ticks, 40 per utility')
    save(O/'split_response.json',dict(description='Post hoc stored factorial. All-old and all-new reproduce sealed deployed actions exactly; mixed policies never deployed or used to adopt. Only actual paid notices and recorded paired terminals were consulted.',decomposition=parts,corners=tot,sources=by))
if __name__=='__main__':main()
