"""Exploratory readback: could the frozen forecast flag a risk of non-repetition BEFORE the new practice? No action thresholds."""
from report455 import *
def auc(p,y):
    lo=p[~y];hi=p[y]
    if not len(lo) or not len(hi):return np.nan
    return ((hi[:,None]>lo).mean()+.5*(hi[:,None]==lo).mean())
def run(out):
    z=read(out,'field');tr=read(out,'train');old=tr['ss'][:,:,0].reshape(-1,K);new=tr['sn'][:,:,1].reshape(-1,K);c=np.zeros((K,S,S),'f8')
    for j in range(K):np.add.at(c[j],(old[:,j],new[:,j]),1)
    m=c.sum(1)+.5;m/=m.sum(1,keepdims=True);trans=(c+S*m[:,None,:])/(c.sum(-1,keepdims=True)+S)
    y=(z['obs'][:,1,6,0]!=z['ret_obs'][:,1]);ii=np.arange(len(y));ret=3+(z['order'][:,3:]==0).argmax(1);q=z['action'][:,1,6,0,0]-K-1;s=z['obs'][:,1,6,0]
    pred=1-z['forecasts'][ii,1,6,ret,q,s];ref=1-trans[q,s,s];prior=np.mean(old!=new,axis=0)[q]
    rng=np.random.default_rng(SEED+41);boot=rng.integers(len(y),size=(4000,len(y)));ans={}
    for name,x in [('reader',pred),('transition_reference',ref),('role_base_rate',prior)]:
        vals=np.array([auc(x[i],y[i]) for i in boot]);ans[name]=dict(mean_predicted=float(x.mean()),observed=float(y.mean()),brier=float(np.mean((x-y)**2)),
                auc=[float(auc(x,y)),*map(float,np.nanquantile(vals,[.025,.975]))])
    diffs=[auc(pred[i],y[i])-auc(ref[i],y[i]) for i in boot]
    ans['reader_minus_transition_auc']=[float(auc(pred,y)-auc(ref,y)),*map(float,np.nanquantile(diffs,[.025,.975]))]
    ans['reader_brier_improvement_vs_transition']=ci((ref-y)**2-(pred-y)**2)
    groups=np.array_split(np.argsort(-pred,kind='stable'),4)
    ans['descriptive_risk_quartiles_high_to_low']=[dict(n=len(i),predicted=float(pred[i].mean()),changed=int(y[i].sum())) for i in groups]
    (out/'applicability.json').write_text(p.enc(ans),encoding='utf8');print(p.enc(ans))
if __name__=='__main__':run(Path(sys.argv[1]))
