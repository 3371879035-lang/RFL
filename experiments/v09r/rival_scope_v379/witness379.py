"""Counterfactuals about the learner, not simulated or imputed environment labels."""
from read379 import *
from learner379 import Evidence,Tree
def dup(net):
    e=Evidence();e.parts={n:list(v) for n,v in net.parts.items()};e.A=net.A.copy();e.cross=net.cross.copy();e.beta=net.beta.copy();return e
def prepare(root,world,k,w,ph):
    d=world/f'{w:03}_{ph}';tag=k+'_failure_duel_'
    with np.load(d/'issued.npz') as s,np.load(d/'observed.npz') as v,np.load(d/'tickets.npz') as tk,np.load(d/'before.npz') as b,np.load(d/'parent_outcomes.npz') as z:
        ix=tk[tag+'site'];rk=tk[tag+'rank'];weight=1/(2*tk[tag+'prob']);Y=v[tag+'target'];g=b['goal'];f=(z[k]&g)==0
        return dict(ix=ix,rk=rk,w=weight,y=Y,f=f[ix],x=s[k+'_x'][ix,rk],basis=s[k+'_basis'][ix,rk],pF=s[k+'_pF'],direct=s[tag+'direct'],mix=s[tag+'mix'],issued=s[tag+'joined'][ix,rk],root=b['root'][ix],g=g[ix],b=s[k+'_b'][ix],par=s[k+'_parent'][ix],r=s[k+'_r'][ix,rk],z=v[tag+'results'])
def addpart(net,d,mask,ph):
    ix=d['ix'][mask];rk=d['rk'][mask];Y=d['y'][mask];w=d['w'][mask]
    net.add(d['x'][mask],Y,d['basis'][mask],d['f'][mask],w,ph=='test')
    if ph=='test':net.learn_gate(d,d['pF'],ix,rk,Y,w)
def impact(mu,alt,g):
    d=mu-alt;return dict(n=len(mu),net=int(d.sum()),better=int((d>0).sum()),worse=int((d<0).sum()),newly_positive=int(((mu>0)&(alt<=0)).sum()),lost_positive=int(((alt>0)&(mu<=0)).sum()))
def one_wit(args):
    rp,i=args;root=Path(rp);world=root/str(i);w=rd(root/'exit.json')['waves'];cfg=rd(root/'start.json')['cfg'];f=rd(world/'frozen.json');gate=rd(world/'adopt.json')
    total=defaultdict(Counter);examples={};maxerr=0.
    for k in K:
        net=Evidence()
        for j in range(w):
            for ph in ('life','test'):
                d=prepare(root,world,k,j,ph);sel=np.arange(len(d['ix']))
                if (j,ph)==(w-1,'test'):
                    without_batch=dup(net);without_batch.refit();without_one=dup(net)
                    surprise=np.abs(d['y'][:,0]-d['issued'][:,0]);t=int(np.argmax(surprise));addpart(without_one,d,sel[sel!=t],ph);without_one.refit()
                    receipt=dict(site_order=t,wave=j,root=int(d['root'][t]),goal=int(d['g'][t]),parent=int(d['par'][t]),favorite=int(d['b'][t]),rival=int(d['r'][t]),parent_failed=bool(d['f'][t]),result_keep_favorite_rival=d['z'][t].tolist(),predicted_before=d['issued'][t].tolist(),actual=d['y'][t].tolist(),triple_inclusion_probability=float(.5/d['w'][t]))
                addpart(net,d,sel,ph)
        net.refit();assert np.allclose(net.beta,f['models'][k+'_failure_duel']['beta'],atol=1e-10)
        variants={'full':net,'without_batch':without_batch,'without_one':without_one};oks={};notes={}
        for ph,j in [('trial',0)]+[('blind',i0) for i0 in range(cfg['blind_panels'])]:
            dir=world/f'{j:03}_{ph}';s=nz(dir/'issued.npz');raw=nz(dir/'observed.npz');t=k+'_'
            with np.load(dir/'before.npz') as be:g=be['goal'];roots=be['root']
            n=len(g);idx=np.arange(n);r=s[t+'r'];p=s[t+'parent'];menu=raw[t+'menu'];um=util(menu[:,0,None],menu,g[:,None]);up=um[idx,p]
            predictions={name:model.predict(s[t+'x'],s[t+'basis'],s[t+'pF'])['joined'] for name,model in variants.items()}
            err=float(np.abs(predictions['full']-s[t+'failure_duel_joined']).max());maxerr=max(maxerr,err);assert err<1.e-7
            cmds={na:choose(pb[:,:,0],r,p) for na,pb in predictions.items()}
            assert np.array_equal(cmds['full'],s[t+'cmd_failure_duel_joined'])
            if ph=='trial':
                oks={na:bool(um[idx,c].sum()>up.sum()) for na,c in cmds.items()};assert oks['full']==gate[t+'failure_duel']
                continue
            for stage in ('candidate','after_trial'):
                actions={nm:act if stage=='candidate' or oks[nm] else p for nm,act in cmds.items()};new=actions['full'];vnew=um[idx,new]
                for name in ('without_batch','without_one'):
                    old=actions[name];vold=um[idx,old];diff=old!=new;key=k+'/'+stage+'/'+name
                    c=total[key];c.update(impact(vnew,vold,g));c['changed']+=int(diff.sum())
                    if stage=='candidate':
                        c['mean_abs_pred_sum']+=float(np.abs(predictions['full'][:,:,0]-predictions[name][:,:,0]).sum())
                    if stage=='candidate' and name=='without_one':
                        for sign in (-1,1):
                            flag=str(sign);hit=np.flatnonzero(np.sign(vnew-vold)==sign)
                            if len(hit) and flag not in notes:
                                l=int(hit[0]);notes[flag]=dict(root=int(roots[l]),panel=j,goal=int(g[l]),p_parent_miss=float(s[t+'pF'][l]),parent=int(p[l]),rivals=r[l].tolist(),before_command=int(old[l]),after_command=int(new[l]),pred_without=predictions[name][l,:,0].tolist(),pred_full=predictions['full'][l,:,0].tolist(),result_keep_before_after=menu[l,[0,old[l],new[l]]].tolist(),net_effect=int(vnew[l]-vold[l]))
        for name in ('without_batch','without_one'):total[k+'/gate/'+name].update(sources=1,adoption_changed=int(oks[name]!=oks['full']))
        examples[k]=dict(selected_without_held_labels=receipt,decisions=notes,whole_adoptions=oks)
    return i,dict(total),examples,maxerr
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();r=E/args.root;cfg=rd(r/'start.json')['cfg'];assert rd(r/'exit.json')['complete']
    with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as p:rr=list(p.map(one_wit,[(str(r),i) for i in cfg['sources']]))
    c=defaultdict(Counter);by={};examples={}
    for i,kvs,e,_ in rr:
        for k,v in kvs.items():c[k].update(v)
        by[i]=kvs;examples[i]=e
    save(r/'report/witness.json',dict(counts=dict(c),sources=by,receipts=examples,max_reconstructed_advantage_error=max(t[3] for t in rr)))
if __name__=='__main__':main()
