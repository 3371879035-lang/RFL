from practice449 import *
class Roots:
    def __init__(self,rt):
        self.roots,self.id=np.unique(rt,return_inverse=True);n=len(self.roots);self.R=np.random.default_rng(449628).integers(n,size=(3000,n),dtype='i4')
    def ci(self,x,sel=None):
        v=np.asarray(x,dtype='f8');g=np.ones(len(v),bool) if sel is None else np.asarray(sel,bool)
        if not g.any():return None
        n=np.bincount(self.id[g],minlength=len(self.roots));m=np.bincount(self.id[g],weights=v[g],minlength=len(n))/np.maximum(1,n);den=(n>0)[self.R].sum(-1);u=m[self.R].sum(-1)[den>0]/den[den>0]
        return [float(m[n>0].mean()),*np.quantile(u,[.025,.975]).tolist()]
def scores(p,y,valid):
    bs=(1+(p*p-2*p*y).sum(-1));ll=-(y*np.log(p.clip(1e-14))).sum(-1);return (bs*valid).sum(1)/valid.sum(1),(ll*valid).sum(1)/valid.sum(1)
def main():
    d=read('field',('rt','b','k','F','Y','valid','legacy','nom','fin','ns','ng','cost','cs','q','gout','flips','p0','ps','pend','tq','td'));n=len(d['rt']);i=np.arange(n);cl=Roots(d['rt']);F=d['F'];Y=d['Y'].mean(1);pY=np.stack([(d['Y']==k).mean(1) for k in range(-2,3)],-1)
    old4=np.zeros_like(d['valid']);old4[i[:,None],d['legacy']]=True;legal=d['valid']&(np.arange(N)!=F[:,None]);assert (old4&~d['valid']).sum()==0 and np.all(Y[i,F]==0)
    yh=[d['Y'][:,k::2].mean(1) for k in (0,1)];win=(yh[0]>0)&(yh[1]>0)&legal;harm=(yh[0]<0)&(yh[1]<0)&legal;opp=win.any(1);op4=(win&old4).any(1);cnt={};m={}
    for j,a in enumerate(ARMS):
        f=d['fin'][:,j];nom=d['nom'][:,j];c=d['cost'][:,j];sq=d['q'][:,j];ns=d['ns'][:,j];ng=d['ng'][:,j];u=Y[i,f];nv=Y[i,nom];allg=d['gout'][:,j].copy();allg[allg==9]=0;gates=allg.sum(1);keep=f!=F;change=nom!=F
        prefix=(d['cs'][:,j]);M0=dict(future=1000*u,area252=1000*u*np.maximum(0,1-c/BUD),area504=1000*u*(1-c/504),fee=c,scouts=ns,confirmations=ng,better_at_84=(win[i,f]&(c<=84)).astype(float),better_at_168=(win[i,f]&(c<=168)).astype(float))
        if a not in ('original448',):
            sb,sl=scores(d['ps'][:,j],pY,legal);bb,bl=scores(d['p0'][:,j],pY,legal);M0.update(forecast_after=-1000*sb,read_improvement=1000*(bb-sb),signed_log_after=-1000*sl)
        m[a]=M0;cnt[a]=dict(summary={k:cl.ci(v) for k,v in M0.items()},search_hist=np.bincount(ns,minlength=3),gate_hist=np.bincount(ng,minlength=5),nominated=int(change.sum()),committed=int(keep.sum()),accepted_later_better_tied_worse=[int((keep&z).sum()) for z in (u>0,u==0,u<0)],nominated_new=int((change&~old4[i,nom]).sum()),committed_new=int((keep&~old4[i,f]).sum()),search_switch=int(((ns==2)&(sq[:,0]!=sq[:,1])).sum()),search_repeat=int(((ns==2)&(sq[:,0]==sq[:,1])).sum()),candidate_expected_measured_future=cl.ci(1000*nv),both_halves_better_nom=int(win[i,nom].sum()),both_halves_better_retained=int(win[i,f].sum()),both_halves_harm_retained=int(harm[i,f].sum()),both_half_better_missed_nom=int((opp&~win[i,nom]).sum()),both_half_better_nom_but_gate_tie=int((win[i,nom]&(gates==0)).sum()),both_half_better_nom_but_gate_loss=int((win[i,nom]&(gates<0)).sum()),new_opportunity_only_future=cl.ci(1000*u,opp&~op4))
    def compare(a,b):
        j,k=ARMS.index(a),ARMS.index(b);f=d['fin'][:,j]!=d['fin'][:,k];nom=d['nom'][:,j]!=d['nom'][:,k];delta=m[a]['future']-m[b]['future'];v={k:cl.ci(x-m[b][k]) for k,x in m[a].items() if k in m[b]}
        return dict(paired=v,questions_differ=int((d['q'][:,j]!=d['q'][:,k]).any(-1).sum()),nominees_differ=int(nom.sum()),finals_differ=int(f.sum()),changed_better_tie_worse=[int((f&z).sum()) for z in (delta>0,delta==0,delta<0)],by_source_area={s:cl.ci(m[a]['area252']-m[b]['area252'],d['k']==s) for s in ('U','T')})
    co={a+' - '+b:compare(a,b) for a,b in [('self',b) for b in ARMS if b!='self']+[('ordinary','four_ordinary'),('ordinary','ordinary_fixed'),('four_self','four_ordinary'),('four_self','original448'),('ordinary','keep'),('adopted_gate_same','best_fixed_same'),('learned_gate_same','best_fixed_same'),('learned_gate_same','gate3_same'),('learned_gate_same','self'),('ordinary_same_count','ordinary')]}
    opps={}
    for k,mask in [('expanded',legal),('old_four',old4&legal)]:
        bay=[]
        for z in (0,1):
            nom=np.where((np.where(mask,yh[z],-10)).max(1)>0,(np.where(mask,yh[z],-10)).argmax(1),F);bay.append(yh[1-z][i,nom])
        opps[k]=dict(observed_better_both_halves=int((win&mask).any(1).sum()),cases_no_any_observed_gain=int((~(((yh[0]>0)|(yh[1]>0))&mask).any(1)).sum()),unavailable_crossfit_selector=cl.ci(1000*(bay[0]+bay[1])/2))
    phases={}
    for k in ('discovery','active','field'):
        dd=ROOT/k;end=rd(dd/'done.json');t0=rd(dd/'start.json')['utc'];z=read(k,('rt',));phases[k]=dict(minutes=(end['utc']-t0)/60,rows=len(z['rt']),roots=len(set(z['rt'])),counts=sum((Counter(j['counts']) for j in end['shards']),Counter()))
    out=dict(utc=time.time(),roots=len(cl.roots),views=n,eligible_program_counts=np.bincount(d['valid'].sum(1),minlength=17),bootstrap_root_repeats=len(cl.R),phases=phases,opportunity=opps,only_new_observed_better=int((opp&~op4).sum()),arms=cnt,contrasts=co)
    wr(ROOT/'result.json',out);print(enc(dict(roots=len(cl.roots),views=n,opportunity=opps,self=cnt['self']['summary'],ordinary=co['self - ordinary'])),flush=True)
if __name__=='__main__':main()
