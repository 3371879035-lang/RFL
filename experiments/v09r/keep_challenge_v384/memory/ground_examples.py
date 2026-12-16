"""Link exact-observation conflicts back to actual archived experiment tickets and both complete simulator trajectories."""
from path384 import *
def find(k,source,root,a):
    for q in sorted((V/str(source)).glob('*_practice')):
        b=pack(q/'before.npz');ll=np.flatnonzero(b['root']==root)
        if not len(ll):continue
        l=int(ll[0]);assert l in pack(q/'before_read.npz')['sel'];t=k+'_';e=int(pack(q/'t1_issued.npz')[t+'early'][l]);need=(l,e,int(pack(q/'t2_before_execution.npz')[t+'base_submit'][l]));y={}
        with gzip.open(q/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                i,ee,u,v,z,tr=json.loads(line)
                if (i,ee,u)==need and v in (-1,a):y[v]=(z,tr)
        base,tr=y[-1];alt,other=y[a];assert tr[:3]==other[:3] and tr[3][:2]==other[3][:2] and tr[3][1]!=a
        g=int(b['goal'][l]);signed=-1 if base & ~alt else int(bool(~base & alt & g));assert signed==int(pack(q/'terminal.npz')[t+'y'][l,5+a])
        facts=np.asarray([[*x,nom,ac] for x,nom,ac in tr[:3]],int).ravel().tolist()+tr[3][0]+[tr[3][1],need[2],g]
        return dict(root=root,source=source,origin=k,paid_wave=q.name,action=a,goal=g,keep_terminal=base,try_terminal=alt,comparison=signed,public_to_decision=facts,keep_trace=tr,test_trace=other)
    raise KeyError(root)
def main():
    a=js(E/'archived_alias.json');out={}
    for key,c in a['examples'].items():
        k,which=key.split('_');z=[find(k,c['source'],c[v],c['action']) for v in ['positive','negative']];assert [r['comparison'] for r in z]==[1,-1]
        if which=='prefix':assert z[0]['public_to_decision']==z[1]['public_to_decision']
        out[key]=z
    write(E/'verified_counterexamples.json',out)
if __name__=='__main__':main()
