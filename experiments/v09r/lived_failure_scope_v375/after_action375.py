"""Post-result feasibility only: keep actual early action fixed; a later observation cannot be used to predict that earlier choice."""
from observation_bound375 import groups
from read375 import *
def main():
    out=defaultdict(Counter);src={};wit=[]
    for i in C['sources']:
        mats={k:[] for k in K}
        for j in range(C['blind_panels']):
            dd=R/str(i)/f'{j:03}_blind';p=nz(dd/'before.npz');a=nz(dd/'actions.npz');raw=nz(dd/'raw.npz')
            idx={int(r):l for l,r in enumerate(p['root'])};frames=np.full((len(idx),2,10),-99,int)
            with gzip.open(dd/'routes.jsonl.gz','rt',encoding='utf8') as lines:
                for line in lines:
                    z=json.loads(line)
                    if z['ev']!='path' or z['r'] not in idx:continue
                    r=idx[z['r']];m=int(z['slot'] is not None)
                    if len(z['tr'])>2:frames[r,m]=[*z['tr'][2][0],z['tr'][2][1]]
            for k in K:
                b=a[k+'_loc'];live=a[k+'_contrast'].astype(int);u=(1-2*b.astype(int))*raw['y'];xx=np.c_[a[k+'_X'],a[k+'_prior'],p['offer'],b,p['goal'],p[k+'_loc_q'],live]
                post=frames[np.arange(len(b)),live];mats[k].append((xx,post,u,p['root'],p['goal']))
        for k in K:
            x,post,u,root,g=[np.concatenate(v) for v in zip(*mats[k])]
            old,_=groups(x,u,root);new,_=groups(np.c_[x,post],u,root)
            _,ix=np.unique(x,axis=0,return_inverse=True);ix=ix.ravel();n=np.bincount(ix);plus=np.bincount(ix,weights=u>0,minlength=len(n));minus=np.bincount(ix,weights=u<0,minlength=len(n))
            mask=((plus>0)&(minus>0))[ix];valid=post[:,0]==2;still=(post[:,8]&g)!=0
            d=dict(previous_min_direction_errors=old['minimum_direction_errors'],with_next_observation=new['minimum_direction_errors'],ambiguous_tasks=int(mask.sum()),reached_next=int((mask&valid).sum()),goal_still_possible_at_next=int((mask&valid&still).sum()),goal_already_lost_at_next=int((mask&valid&~still).sum()))
            src[f'{i}/{k}']=d;out[k].update(d)
            for group in np.unique(ix[mask]):
                inds=np.flatnonzero(ix==group);a0=inds[u[inds]>0];a1=inds[u[inds]<0]
                yz=next(((l,r) for l in a0 for r in a1 if np.any(post[l]!=post[r]) and valid[l] and valid[r]),None)
                if yz:
                    il=list(yz);wit.append(dict(source=i,k=k,roots=root[il].tolist(),same_committed_early_action=int(x[il[0],-1]),actual_opposite_t1_improvements=u[il].tolist(),later_public=post[il].tolist(),alive_goal=still[il].tolist()));break
    save(R/'report/next_observation.json',dict(note='Retrospective localization bound on a later, genuinely reached public frame after an identical committed action within each initial group. It does not establish that a legal later correction improves results, and is not fed back into V375.',counts=out,sources=src,witnesses=wit))
if __name__=='__main__':main()
