"""Does the exact information the late predictor saw uniquely identify an actual paired effect?
Counts only its own purchased fresh practice and its common independent audit; never selects an action or trains on a holdout."""
from read377 import *
def source_scope(it):
    root,i=it;root=Path(root);world=root/str(i);w=rd(root/'exit.json')['waves'];cfg=rd(root/'start.json')['config']
    book={(k,q):{} for k in K for q in Q};out=defaultdict(Counter);wits={}
    for ph,j in [('practice',v) for v in range(w)]+[('blind',v) for v in range(cfg['blind_panels'])]:
        d=world/f'{j:03}_{ph}';es=nz(d/'early.npz')
        with np.load(d/'before.npz') as f:rs=f['root'][es['sel']];go=f['goal'][es['sel']]
        with np.load(d/'predictions.npz') as p,np.load(d/'outcomes.npz') as f:
            for k in K:
                t=k+'_';v=unpack(p[t+'obs']);e=es[t+'early'][es['sel']]
                x=np.ascontiguousarray(np.c_[es[t+'core'],v,v*(2*e.astype(int)-1)[:,None],v*np.where(go==1,1.,-1.)[:,None]],dtype='<f4')
                labels=f[t+'label'];z=f[t+'z']
                for q in Q:
                    db=book[k,q];tag=k+'/'+q
                    cmd=p[t+(q+'_query' if ph=='practice' else 'audit')];lb=labels[np.arange(len(cmd)),cmd]
                    for h,(a,l) in enumerate(zip(cmd,lb)):
                        key=x[h].tobytes(),int(a);sg=int(U[l]);tt=int(D[l]);hist=db.get(key)
                        if ph=='practice':
                            if hist is None:hist=db[key]=[np.zeros((3,3),np.int32),{}]
                            hist[0][tt,sg+1]+=1
                            if sg!=0:
                                if sg not in hist[1]:hist[1][sg]=[j,int(rs[h]),int(go[h]),int(a),int(z[h,0]),int(z[h,a]),tt]
                                if -sg in hist[1] and tag not in wits:wits[tag]=[hist[1][-1],hist[1][1]]
                        else:
                            c=out[tag+'/audit'];c.update(roots=1)
                            if hist is None:c.update(no_exact_new_practice=1)
                            else:
                                n=hist[0].sum(0);c.update(seen_exact=1,seen_both_signs=int(min(n[0],n[2])>0),unseen_signed_outcome=int(n[sg+1]==0))
    for (k,q),b in book.items():
        c=out[k+'/'+q+'/practice']
        for h,_ in b.values():
            n=h.sum(0);c.update(keys=1,purchased=int(n.sum()),multiple_keys=int(n.sum()>1),both_sign_keys=int(min(n[0],n[2])>0),both_sign_receipts=int(n.sum())*int(min(n[0],n[2])>0),min_opposite_mistakes=int(min(n[0],n[2])),min_opposite_mistakes_given_future_time=int(np.minimum(h[:,0],h[:,2]).sum()),minority_of_three_signed=int(n.sum()-n.max()))
    return i,dict(out),wits
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();base=E/args.root;cfg=rd(base/'start.json')['config'];assert rd(base/'exit.json')['complete']
    with ProcessPoolExecutor(max_workers=min(6,len(cfg['sources']))) as ex:r=list(ex.map(source_scope,[(str(base),i) for i in cfg['sources']]))
    tot=defaultdict(Counter);examples={};per={}
    for i,c,eg in r:
        for tag,v in c.items():tot[tag].update(v)
        examples[i]=eg;per[i]=c
    save(base/'report/scope.json',dict(note='Keys separate training lineage, actual t=2 float32 feature vector and purchased request. Counts are finite observed contradiction witnesses only, not population irreducible rates. Adding actual execution divergence is a retrospective diagnostic, not allowed before action. Missing exact practice is not evidence that similarity learning is useless. Examples are [wave, root, goal bit, command, keep result bits, requested result bits, timing].',counts=dict(tot),sources=per,examples=examples))
if __name__=='__main__':main()
