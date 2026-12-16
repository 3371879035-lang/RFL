"""Paired event-time outcomes. Native worlds are shared, parameter seeds are not new samples."""
from field460 import *
from collections import defaultdict
MEAS='A_initial A_final portfolio_initial portfolio_final A_area sustained_cost reached early_fail first_fail middle_fail late_fail actual_steps cost_initial ask_initial sent_initial dep_initial dep_final retained_new retained_new_wide verify_events B_sent B_deployed B_gain first_receipt_process first_receipt_outcome'.split()
def loadfield(out):
    start=p.rd(out/'start.json');done=p.rd(out/'complete.json');assert start['fixed_checkpt']==done['checkpoint_sha']
    zs=defaultdict(list);gr=[];sh=[]
    for win in range(done['windows']):
        fold=out/f'w_{win:03}'
        for it in p.rd(fold/'index.json'):
            f=fold/it['file'];assert p.dig(f)==it['sha']
            if not it['rows']:continue
            with np.load(f) as v:
                for k in v.files:zs[k].append(v[k])
            gr.extend([win]*it['rows']);sh.extend([it['shard']]*it['rows'])
    z={k:np.concatenate(v) for k,v in zs.items()};z['window']=np.array(gr);z['shard']=np.array(sh);return z
def training_diagnostics(train):
    vv=defaultdict(list)
    for f in sorted(train.glob('w_*/data_*.npz')):
        with np.load(f) as z:
            for k in ('source','explore','probe','checks','future','grammar','novel'):
                if z.files:vv[k].append(z[k])
    v={k:np.concatenate(a) for k,a in vv.items()};out={}
    for typ,mask in [('fixed',v['source']==0),('native',v['source']==1),('native_random',(v['source']==1)&(v['explore']==1)),('native_previous_weights',(v['source']==1)&(v['explore']==0))]:
        pr=v['probe'][mask];ck=v['checks'][mask].sum(-1);fy=v['future'][mask].mean(-1)
        out[typ]=dict(rows=len(pr),mean_grammar=v['grammar'][mask].mean(),frac_proposed_outside_fixed=v['novel'][mask].mean(),
           process_changed_fraction=(pr//5!=0).mean(),nonzero_external_probe_fraction=(pr%5!=2).mean(),
           confirm_gates_positive=(ck>0).sum(),positive_confirm_and_positive_future_slots=((ck>0)&(fy>0)).sum(),
           any_confirmed_positive_future_rows=((ck>0)&(fy>0)).any(-1).sum(),slots=ck.size)
    return out
def props(z,m,s,a):
    ii=np.arange(len(z['roots']));acts=z['actions'][:,m,s,a];c=J;inc=acts[:,:,c['deployed']];prior=acts[:,:,c['inc_before']];nom=acts[:,:,c['nom']]
    sent=acts[:,:,c['sent']].astype(bool);where=sent&(acts[:,:,c['check_sum']]>0)
    assert np.array_equal(np.where(where,nom,prior),inc) and np.all(acts[:,:,c['sent']]==(acts[:,:,c['verify_fee']]>0))
    assert np.array_equal(prior[:,1:],inc[:,:-1]) and not np.any(prior[:,0])
    assert np.all((acts[:,:,c['q']]>0)==(acts[:,:,c['probe_fee']]>0)) and np.all(~sent|(prior!=nom))
    uses=acts[:,:,c['total_used']];td=acts[:,:,c['A_decided_at']];bfee=acts[:,:,c['Bfee']]
    assert np.array_equal(uses,td+bfee) and np.array_equal(np.diff(np.column_stack((z['prefix'],uses)),axis=1),acts[:,:,c['probe_fee']]+acts[:,:,c['verify_fee']]+bfee)
    assert np.all(uses[:,0]<=504) and np.all(np.diff(uses,axis=1)<=210) and np.all(uses[:,-1]<=924)
    fy=np.stack([z['future'][ii,m,s,inc[:,t]] for t in range(3)],1);fl=np.stack([z['fail'][ii,m,s,inc[:,t]] for t in range(3)],1)
    assert (np.abs(fy)<=2).all() and (fl<=1).all();g=fy.mean(-1);cost=np.diff(np.column_stack((td,np.full(len(ii),925))),axis=1)
    assert (cost>=0).all()
    above=g>=1/32;keep=np.logical_and.accumulate(above[:,::-1],axis=1)[:,::-1];hit=np.where(keep,td,925).min(1)
    bsent=acts[:,0,c['Bsent']];bdep=acts[:,0,c['Bdeployed']];bv=z['bfuture'].mean(-1)*bdep
    flags=z['pginfo'][ii,m,s,np.maximum(0,inc[:,-1]-1)]
    fails=np.stack([fl[:,t,t*8:(t+1)*8].sum(-1) for t in range(3)],1)
    q=acts[:,0,c['q']];sy=acts[:,0,c['token']]
    vals=[1000*g[:,0],1000*g[:,-1],500*(bv+g[:,0]),500*(bv+g[:,-1]),1000*(g*cost).sum(-1)/925,hit,(hit<925).astype(float),fails.sum(-1),
          *fails.T,uses[:,-1],uses[:,0],q>0,sent[:,0],inc[:,0]>0,inc[:,-1]>0,(inc[:,-1]>0)*flags[:,1],(inc[:,-1]>0)*flags[:,2],sent.sum(-1),
          bsent,bdep,bv*1000,(q>0)&(sy//5!=0),(q>0)&(sy%5!=2)]
    assert len(vals)==len(MEAS);return np.stack(vals,-1).astype('f8')
def inspect_receipt(z,cell,m,s,a,aseal):
    n=len(z['roots']);ii=np.arange(n);va=z['actions'][:,m,s,a,0];vs=z['actions'][:,m,s,aseal,0];q=va[:,J['q']]
    assert np.array_equal(va[:,[J['q'],J['token'],J['probe_fee']]],vs[:,[J['q'],J['token'],J['probe_fee']]])
    pre=z['prepost'][:,m,s,a,0];post=z['prepost'][:,m,s,a,1];sea=z['prepost'][:,m,s,aseal,1]
    assert np.array_equal(pre,sea)
    diff=cell[:,m,s,a]-cell[:,m,s,aseal];d=diff[:,MEAS.index('A_initial')];d2=diff[:,MEAS.index('A_final')];port=diff[:,MEAS.index('portfolio_initial')]
    pcs=va[:,J['nom']]!=vs[:,J['nom']];examples={}
    for key,mask in [('helped',d>0),('harmed',d<0),('changed_but_no_A_gain',pcs&(d==0))]:
        ix=np.nonzero(mask)[0]
        if len(ix):
            i=int(ix[0]);examples[key]=dict(root=int(z['roots'][i,0]),B=int(z['roots'][i,1]),switch=int(z['switch'][i]),window=int(z['window'][i]),shard=int(z['shard'][i]),
                question=int(q[i]),receipt=int(va[i,J['token']]),fee=int(va[i,J['probe_fee']]),read_nom=int(va[i,J['nom']]),seal_nom=int(vs[i,J['nom']]),
                read_four_sum=int(va[i,J['check_sum']]),seal_four_sum=int(vs[i,J['check_sum']]),read_sent=int(va[i,J['sent']]),seal_sent=int(vs[i,J['sent']]),
                read_inc=int(va[i,J['deployed']]),seal_inc=int(vs[i,J['deployed']]),relative_initial_external_sum_out_of_32=int(round(d[i]*32/1000)),
                forecast_before=pre[i],after=post[i])
    helpmask=(d>0);return dict(settings=n,asked=int((q>0).sum()),forecast_changed=int(((np.abs(post-pre).max(-1)>1e-8)&(q>0)).sum()),
        nominations_changed=int(pcs.sum()),different_initial_inc=int((va[:,J['deployed']]!=vs[:,J['deployed']]).sum()),
        initial_A_help=int((d>0).sum()),initial_A_harm=int((d<0).sum()),initial_A_help_distinct_A_roots=int(len(np.unique(z['roots'][helpmask,0]))),
        final_A_help=int((d2>0).sum()),final_A_harm=int((d2<0).sum()),portfolio_initial_help=int((port>0).sum()),portfolio_initial_harm=int((port<0).sum()),example=examples)
def make_report(train,field,rep):
    rep.mkdir();z=loadfield(field);n=len(z['roots']);ii=np.arange(n);aidx={k:i for i,k in enumerate(ARMS)}
    cell=np.empty((n,6,2,len(ARMS),len(MEAS)))
    for m in range(6):
        for s in range(2):
            for a in range(len(ARMS)):cell[:,m,s,a]=props(z,m,s,a)
    means={};stats={};seedstats={};reads={};sourceinfo={};conditions={};study=p.rd(field/'complete.json');tr=p.rd(train/'training.json')
    g=z['window'];G=len(np.unique(g));assert G==16
    rng=np.random.default_rng(20261211460);mult=rng.multinomial(G,[1/G]*G,size=4000);counts=np.bincount(g,minlength=G);den=mult@counts
    def bounds(v):
        sums=np.stack([v[g==k].sum(0) for k in range(G)]);bs=(mult@sums)/den[:,None]
        return dict(zip(MEAS,np.column_stack((v.mean(0),np.quantile(bs,[.025,.975],axis=0).T))))
    def record(k,mat):
        # mat has [native-settings, paired parameter initials, measurements]. Do not multiply number of task roots by seed count.
        v=mat.mean(1);stats[k]=bounds(v);seedstats[k]=[dict(zip(MEAS,q)) for q in mat.mean(0)]
        conditions[k]={nm:dict(zip(MEAS,v[z['switch']==sw].mean(0))) for sw,nm in enumerate(('keep','switch'))}
    for mode,mi in zip(MODES,(0,1)):
        c=cell[:,mi::2]
        for src,nm in enumerate(('fixed','native')):
            for a,arm in enumerate(ARMS):
                k=f'{mode}/{nm}/{arm}';means[k]=dict(zip(MEAS,c[:,:,src,a].mean((0,1))))
            for r,b in [('adaptive','adaptive_sealed'),('one','one_sealed'),('one','ordinary'),('adaptive','ordinary'),('ordinary','direct')]:
                record(f'{mode}/{nm}/{r}-{b}',c[:,:,src,aidx[r]]-c[:,:,src,aidx[b]])
            for arm in ('adaptive','one'):
                reads[f'{mode}/{nm}/{arm}']=[inspect_receipt(z,cell,m,src,aidx[arm],aidx[arm+'_sealed']) for m in range(mi,6,2)]
            pg=z['pginfo'][:,mi::2,src];sourceinfo[f'{mode}/{nm}']=dict(slots=int(pg.shape[0]*pg.shape[1]*pg.shape[2]),two_edit_fraction=float((pg[:,:,:,0]==2).mean()),
                outside_fixed_fraction=float(pg[:,:,:,1].mean()),outside_entire_legacy_catalog_fraction=float(pg[:,:,:,2].mean()))
        dd=c[:,:,1]-c[:,:,0]
        for a,arm in enumerate(ARMS):record(mode+'/native-fixed/'+arm,dd[:,:,a])
        for arm in ('adaptive','one'):record(mode+'/incremental_read/'+arm,dd[:,:,aidx[arm]]-dd[:,:,aidx[arm+'_sealed']])
    for s,nm in enumerate(('fixed','native')):
        cd=cell[:,0::2,s]-cell[:,1::2,s]
        record('loss/paired-symmetric/'+nm+'/adaptive',cd[:,:,0])
        record('loss/paired-symmetric/'+nm+'/adaptive_read_increment',cd[:,:,0]-cd[:,:,1])
    assert not z['pginfo'][:, :,0,:,1:].any()
    D=dict(note='No model selection. Differences [mean, block bootstrap p2.5, p97.5], sixteen shared field windows; conditional on source and these checkpoints. Goal failures per 24 offered applications. Source effects and reading effects are different contrasts.',
        measured=MEAS,arms=ARMS,counts=study,train={k:v for k,v in tr.items() if k not in ('windows','counts','source')},training_diagnostics=training_diagnostics(train),
        native_slate=sourceinfo,grammar_mean=float(z['grammar'].mean()),grammar_median=float(np.median(z['grammar'])),grammar_range=[int(z['grammar'].min()),int(z['grammar'].max())],
        mean=means,contrasts=stats,initializations=seedstats,paired_regimes=conditions,receipt_effects=reads)
    p.wr(rep/'results.json',D)
    with (rep/'arm_means.csv').open('x',encoding='utf-8-sig') as f:
        f.write('mode,slate,arm,'+','.join(MEAS)+'\n')
        for k,v in means.items():f.write(k.replace('/',',')+','+','.join(f'{x:.9g}' for x in v.values())+'\n')
    with (rep/'paired_contrasts.csv').open('x',encoding='utf-8-sig') as f:
        f.write('contrast,measure,mean,block_lo,block_hi\n')
        for k,v in stats.items():
            for metric,row in v.items():f.write(','.join([k,metric,*[f'{a:.9g}' for a in row]])+'\n')
    shutil.copyfile(HERE/'report460.py',rep/'report460.py')
if __name__=='__main__':make_report(*[Path(a).resolve() for a in sys.argv[1:]])
