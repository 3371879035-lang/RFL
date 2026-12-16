"""Stored-only readout; no game or learner process is imported."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,gzip,json,sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;R=E/'run1';O=R/'report'
def read(p):return json.loads(p.read_bytes())
def load(p):
    with np.load(p,allow_pickle=False) as a:return dict(a)
C=read(E/'contract.json');K=C['histories'];MM=['never','learned','random','masked','plugin','all_posthoc']
def save(p,a):p.write_text(json.dumps(a,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def csvout(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def bit_utility(a,b,g):
    return np.where((a&~b)!=0,-1,((g&b&~a)!=0).astype(int))
def votes(a,base,y,m,refreads):
    flip=a!=base;gain=(a.astype(int)-base.astype(int))*y
    win=int((gain>0).sum());lose=int((gain<0).sum());n=int(m.sum());net=win-lose
    return dict(eligible=len(y),informative=int(np.count_nonzero(y)),reads=n,refreads=int(refreads),changed=int(flip.sum()),improved=win,harmed=lose,neutral_flip=int((flip&(y==0)).sum()),net=net,ticks=40*net-(n-int(refreads)))
def table(waves,source):
    rows=[];choices=[];training=[];world=R/str(source);phys=Counter();blindphys=Counter();seen=set();pre_gen={k:-1 for k in K};pub_gen=pre_gen.copy()
    for b in range(waves+1):
        phases=['blind'] if b==waves else ['field','practice','trial']
        for ph in phases:
            dd=world/f'{b:03}_{ph}';done=read(dd/'done.json');c=done['physical'];(blindphys if ph=='blind' else phys).update(c)
            # Check the whole-policy adoption actually becomes next entry, not a shadow score.
            if ph in ('field','blind'):
                weights=load(world/('frozen.npz' if ph=='blind' else f'{b:03}_entry.npz'))
                for k in K:
                    if pre_gen[k]>=0:
                        q=load(world/f'{pre_gen[k]:03}_tested.npz')
                        for a in ('public','each','freq','gate'):assert np.array_equal(weights[k+'_live_'+a],q[k+'_proposal_'+a])
                    if pub_gen[k]>=0:
                        q=load(world/f'{pub_gen[k]:03}_tested.npz');assert np.array_equal(weights[k+'_public'],q[k+'_proposal_public'])
            z=done['metrics']
            if ph=='practice':
                h=load(dd/'forecast.npz');mv=load(dd/'decided.npz');out=load(dd/'terminal.npz');ids=set(map(int,h['root']));assert len(ids)==len(out['y']) and not (ids&seen);seen|=ids
                y=bit_utility(out['z0'],out['z1'],h['goal']);assert np.array_equal(y,out['y']) and np.isin(mv['notice'],np.arange(3,8)).all()
                for k in K:
                    d=(mv[k+'_after'].astype(int)-h[k+'_a0'].astype(int))*y
                    assert np.array_equal(mv[k+'_after'],h[k+'_a'][np.arange(len(y)),mv['notice']-3])
                    assert z[k]['positive']==int((d>0).sum()) and z[k]['negative']==int((d<0).sum()) and z[k]['total']==len(seen)
                    training.append(dict(source=source,wave=b,k=k,purchased=len(y),switch=z[k]['switch'],better=z[k]['positive'],worse=z[k]['negative'],total=len(seen)))
            elif ph=='field':
                for k in K:
                    for a in ['anchor','public','live_never','live_learned','live_random','live_masked','live_plugin','proposal_learned']:
                        rows.append(dict(source=source,wave=b,k=k,variant=a,ordinary=c['opened'],**z[k+'_'+a]))
            elif ph=='trial':
                ch=read(world/f'{b:03}_adopt.json')
                for k in K:
                    old=pre_gen[k];op=pub_gen[k]
                    dt=z[k+'_proposal_learned']['ticks']-z[k+'_live_learned']['ticks'];dp=z[k+'_public_new']['ticks']-z[k+'_public']['ticks']
                    keep=b if dt>0 else old;pub=b if dp>0 else op;t=ch[k]
                    assert (old,keep,dt,op,pub,dp)==(t['prior'],t['kept'],t['trial_delta_ticks'],t['public_prior'],t['public_kept'],t['public_delta_ticks'])
                    pre_gen[k],pub_gen[k]=keep,pub;choices.append(dict(source=source,wave=b,k=k,**t))
    return rows,training,choices,phys,blindphys
def alias(h,y,s,source):
    groups=defaultdict(list)
    for j in range(len(y)):
        key=(h['h'][j].tobytes(),h['l'][j].tobytes(),h['op'][j].tobytes(),h['arr'][j].tobytes(),int(h['orig'][j]),int(h['goal'][j]),int(h['offer'][j]))
        groups[key].append(j)
    stim=np.random.default_rng(3715907+source);floor=cf=refined=cf2=pat2=0;null=np.zeros(499,int);wit=None
    for jj in groups.values():
        ii=np.array(jj);yy=y[ii];ss=s[ii]-3;levels=np.unique(ss);pat2+=len(levels)
        a=yy>0;b=yy<0;v=int(min(a.sum(),b.sum()));floor+=v
        if v==0:continue
        cf+=1;u=np.bincount(ss[a],minlength=5);w=np.bincount(ss[b],minlength=5);val=int(np.minimum(u,w).sum());refined+=val;cf2+=int(((u>0)&(w>0)).sum())
        if len(levels)==1:null+=v;continue
        # Vectorised independent within-context permutations preserving the full 3 outcome classes.
        perm=np.argsort(stim.random((499,len(ss))),axis=1);sim=ss[perm]
        null+=sum(np.minimum(((sim==z)&a).sum(1),((sim==z)&b).sum(1)) for z in levels)
        if not wit and val<v:
            for j in ii:
                alts=ii[(y[ii]==-y[j])&(s[ii]!=s[j])]
                if y[j] and len(alts):
                    m=int(alts[0]);wit=dict(source=source,roots=[int(h['root'][j]),int(h['root'][m])],observations=[h['op'][j].tolist(),h['arr'][j].tolist()],goal=int(h['goal'][j]),offer=int(h['offer'][j]),announcements=[int(s[j]),int(s[m])],signed_outcomes=[int(y[j]),int(y[m])]);break
    return dict(eligible=len(y),patterns=len(groups),patterns_with_notice=pat2,ambiguous=cf,ambiguous_with_notice=cf2,floor=floor,floor_with_notice=refined),null,wit
def blind(waves,source):
    dd=R/str(source)/f'{waves:03}_blind';done=read(dd/'done.json');f=load(dd/'forecast.npz');z=load(dd/'decided.npz');o=load(dd/'terminal.npz');s=load(dd/'audit_only.npz')['notice']
    y=bit_utility(o['z0'],o['z1'],f['goal']);assert np.array_equal(y,o['y']);n=len(y);idx=np.arange(n);shared=z['notice'];zero=np.zeros(n,bool)
    assert np.all((shared<0)|(shared==s)) and ((shared<0).sum()==done['physical']['audit_only_reads'])
    # Independently recover the two scored terminal paths from the native trace.
    where={int(r):i for i,r in enumerate(f['root'])};term=np.full((n,2),-1,int);steps=np.zeros((n,2),int)
    with gzip.open(dd/'routes.jsonl.gz','rt',encoding='utf8') as fh:
        for line in fh:
            v=json.loads(line)
            if v['ev']=='path' and v['r'] in where:
                j=where[v['r']];a=int(v['slot'] is not None);assert term[j,a]==-1
                term[j,a]=v['z'];steps[j,a]=len(v['tr'])
    assert np.array_equal(term,np.column_stack((o['z0'],o['z1']))) and np.array_equal(steps,np.column_stack((o['n0'],o['n1'])))
    result=[];quality=[];proof=[]
    for k in K:
        for tag in ('live','proposal'):
            p=k+'_'+tag;mask={m:f[p+'_'+m+'_ask'] for m in MM if m!='all_posthoc'}
            mask['all_posthoc']=np.ones(n,bool)
            predicted=f[p+'_a'];a0=f[p+'_a0'];aa={m:z[p+'_'+m] for m in MM if m!='all_posthoc'};aa['all_posthoc']=predicted[idx,s-3]
            assert not mask['never'].any() and np.array_equal(mask['learned'],mask['masked'])
            for start in range(0,n,C['slate']):
                sl=slice(start,start+C['slate'])
                assert mask['learned'][sl].sum()==mask['random'][sl].sum()<=len(y[sl])//2
            for m in MM:
                q=mask[m];a=aa[m]
                assert np.array_equal(a,np.where(q,predicted[idx,s-3],a0) if m not in ('never','masked') else a0)
                ref=done['metrics'].get(p+'_'+m);raw=votes(a,f[k+'_anchor'],y,q,0)
                if ref:assert all(raw[i]==ref[j] for i,j in [('improved','better'),('harmed','worse'),('ticks','ticks'),('reads','reads')])
            for m,vv in aa.items():
                for nam,ref,paid in [('never',a0,0),('random',aa['random'],mask['random'].sum()),('anchor',f[k+'_anchor'],0),('independent_public',z[k+'_public'],0)]:
                    result.append(dict(source=source,k=k,bundle=tag,method=m,ref=nam,**votes(vv,ref,y,mask[m],paid)))
            for how,m in [('all',np.ones(n,bool)),('selected',mask['learned']),('random',mask['random'])]:
                cal=f[p+'_m'][idx,s-3];common=f[p+'_avg'];delta=(aa['all_posthoc'].astype(int)-a0.astype(int))*y
                quality.append(dict(source=source,k=k,bundle=tag,subset=how,n=int(m.sum()),sse_without=float(((common[m]-y[m])**2).sum()),sse_with=float(((cal[m]-y[m])**2).sum()),estimated=float(f[p+'_G'][m].sum()),actual=int(delta[m].sum())))
            corrected=(aa['learned'].astype(int)-a0.astype(int))*y
            for sign in (1,-1):
                jj=np.flatnonzero(corrected==sign)
                if len(jj):
                    j=int(jj[0]);proof.append(dict(source=source,k=k,bundle=tag,gain=sign,root=int(f['root'][j]),read=int(s[j]),goal=int(f['goal'][j]),before=bool(a0[j]),after=bool(aa['learned'][j]),no_request=int(o['z0'][j]),request=int(o['z1'][j]),forecast_value=float(f[p+'_G'][j])))
    return result,quality,proof,alias(f,y,s,source)
def one(task):
    waves,src=task;return table(waves,src),blind(waves,src)
def main():
    exit=read(R/'exit.json');assert exit['complete'];waves=exit['waves'];O.mkdir()
    with ProcessPoolExecutor(max_workers=8) as e:res=list(e.map(one,((waves,i) for i in C['sources'])))
    field=[];train=[];adopt=[];actions=[];nll=[];proof=[];alias_sum=Counter();null=np.zeros(499,int);alias_w=[];cost=Counter();end=Counter()
    for (a,b,c,co,ec),(d,q,p,(ali,nu,wi)) in res:
        field+=a;train+=b;adopt+=c;cost.update(co);end.update(ec);actions+=d;nll+=q;proof+=p;alias_sum.update(ali);null+=nu
        if wi:alias_w.append(wi)
    assert cost==Counter(exit['train']) and end==Counter(exit['final'])
    for name,rs in [('field',field),('practice',train),('adoptions',adopt),('blind_actions',actions),('blind_forecasts',nll)]:csvout(O/(name+'.csv'),rs)
    def group(rows,keys,vals):
        out=defaultdict(Counter)
        for r in rows:out['/'.join(str(r[k]) for k in keys)].update({k:r[k] for k in vals})
        return dict(out)
    effects=group(actions,['k','bundle','method','ref'],['eligible','informative','reads','refreads','changed','improved','harmed','neutral_flip','net','ticks'])
    field_scope=group(field,['k','variant'],['ordinary','reads','net','ticks','better','worse'])
    qual=group(nll,['k','bundle','subset'],['n','sse_without','sse_with','estimated','actual'])
    save(O/'witnesses.json',dict(action=proof,alias=alias_w))
    observed=alias_sum['floor_with_notice'];save(O/'ambiguity.json',dict(**alias_sum,permutes=499,permuted_refined_avg=float(null.mean()),permuted_refined_quantiles=np.quantile(null,[.025,.5,.975]).tolist(),one_sided_fraction_with_plus1=float((1+np.count_nonzero(null<=observed))/(1+len(null))),first_witness=next(iter(alias_w),None)))
    totals={k:sum(z['kept']==z['wave'] for z in adopt if z['k']==k) for k in K};summ=dict(waves=waves,measured_seconds=read(R/'training_end.json')['seconds'],physical_train=cost,physical_blind=end,adoptions=totals,blind=effects,prequential_field=field_scope,quality=qual,practices=group(train,['k'],['purchased','switch','better','worse']),complete=True)
    save(O/'summary.json',summ)
if __name__=='__main__':main()
