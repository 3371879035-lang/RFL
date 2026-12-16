"""Same physical request, same old action & read status, close old confidence: no new sample or fitted policy."""
from read375 import *
def main():
    assert rd(R/'exit.json')['complete'];t=defaultdict(Counter);src=defaultdict(Counter);examples=[]
    for i in C['sources']:
        folder=R/str(i);frozen=nz(folder/'frozen.npz')
        for j in range(C['blind_panels']):
            p=folder/f'{j:03}_blind';pub=nz(p/'before.npz');a=nz(p/'actions.npz');u=nz(p/'raw.npz')['y']
            for k in K:
                tag=k+'_';b=a[tag+'loc'];x=a[tag+'X'];prior=a[tag+'prior'];q=pub[tag+'loc_q'];coin=pub['coin'];d=(1-2*b.astype(int))*u
                cats=np.column_stack((b,q,pub['goal'],pub['offer']));key,inv=np.unique(cats,axis=0,return_inverse=True);inv=inv.ravel();pair=[]
                vals={'unchanged_forecast':prior}
                for ar in A:vals[ar+'_live']=M.score(x,prior,frozen[tag+ar+'_live']);vals[ar+'_estimate']=M.score(x,prior,frozen[tag+ar+'_fit'])
                vals['fresh_direction']=a[tag+'contrast_forecast'][:,1]
                for g in range(len(key)):
                    ix=np.flatnonzero(inv==g);ix=ix[np.lexsort((coin[ix],prior[ix]))];nt=len(ix)//2
                    if nt:pair.extend(ix[:nt*2].reshape(-1,2).tolist())
                pp=np.array(pair,dtype=int).reshape(-1,2);left,right=pp.T;diff=d[left]-d[right]
                for lab,mu in vals.items():
                    pred=mu[left]-mu[right];sel0=diff!=0
                    for sub,sel in [('different',sel0),('opposite',d[left]*d[right]<0)]:
                        pr=np.where(abs(pred)<1e-12,0,np.sign(pred));y=pr[sel]*np.sign(diff[sel]);rr=dict(all_pairs=len(pp),eligible=int(sel.sum()),win=int((y>0).sum()),loss=int((y<0).sum()),tie=int((y==0).sum()),squared=float(((pred[sel]-diff[sel])**2).sum()))
                        t['rank/'+k+'/'+lab+'/'+sub].update(rr);src[f'{i}/{k}/{lab}/{sub}'].update(rr)
                for ar in ['contrast','uniform','direct','raw_failure','no_failure']:
                    mv=a[tag+ar];chosen=mv!=b;m=int(chosen.sum());near=np.lexsort((coin,-prior))[:m];rt=t['costmatch/'+k+'/'+ar];rt.update(changes=m,observed=int(d[chosen].sum()),least_confident=int(d[near].sum()))
                    for g in range(len(key)):
                        ix=np.flatnonzero(inv==g);ix=ix[np.lexsort((coin[ix],prior[ix]))]
                        for st in range(0,len(ix),12):
                            bucket=ix[st:st+12];cnt=int(chosen[bucket].sum())
                            rt['expected_random_same_context_and_confidence']+=float(cnt*d[bucket].mean())
                # No retrospectively chosen case enters estimation. Archive one useful and one misleading within-line example if available.
                mu=vals['contrast_live'];flip=a[tag+'contrast']!=b
                for correct in [True,False]:
                    ok=(d[left]*d[right]<0)&(flip[left]!=flip[right])&(((mu[left]-mu[right])*diff>0)==correct)
                    ids=np.flatnonzero(ok)
                    if len(ids) and not any(z['source']==i and z['k']==k and z['ordered_correctly']==correct for z in examples):
                        h=pp[ids[0]]
                        examples.append(dict(source=i,k=k,ordered_correctly=correct,task=pub['root'][h].tolist(),baseline_request=b[h].tolist(),offer=pub['offer'][h].tolist(),bought_notice=q[h].tolist(),goal=pub['goal'][h].tolist(),prior=prior[h].tolist(),gain_prediction=mu[h].tolist(),actual_flip_gain=d[h].tolist(),changed_action=flip[h].tolist()))
    save(R/'report/same_edit.json',dict(readout='Adjacent by prior inside exactly equal original request, public offer, active goal and reading flag. No hidden notice in the matching. Descriptive paired comparisons, not independent training cases.',counts=t,sources=src,examples=examples))
if __name__=='__main__':main()
