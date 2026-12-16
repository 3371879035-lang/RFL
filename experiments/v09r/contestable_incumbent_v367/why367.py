"""Post-hoc mathematical diagnosis of V367's deployed action representation, not a new candidate or run.
Known BEFORE diagnosis: aggregate true-36 raw -157/-43, novel -161/-26; ordinary vs extra-gate +12/+24 vs +3/+8.
At ridge optimum lambda D = sum_j w_j h_j (onehot(y_j)-p_j)^T. On another root this gives its margin shift by
dot products with those actual receipts. Group terms from zero/signed feedback at the FULL solution (not leave-out effects).
For every actually changed blind decision, ask if scalar mean-discovery-context correction alone crosses I's local margin.
Use all eligible discovery frames for the reference mean, without a nearest-neighbour threshold, without blind fitting,
and without scoring counterfactuals in places with no pair. A sufficient common shift is a property of the READOUT,
not proof that history was irrelevant or any environmental event caused failure."""
from arena367 import *
from collections import defaultdict
from scipy.special import softmax
import json
O=R/'report'
def work(i):
    B.setup_cpu();rows=[];amounts=[];b=0;asks=None;pending=None
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);ev=r['ev'];ph=r.get('ph')
            if ev=='discovery_seal':
                asks=r['ask'];receipts=defaultdict(dict);A=rd(R/f'{i}_{b}_discover.npz')
            elif ev=='path' and ph=='discover':receipts[r['r']][int(r['slot'] is not None)]=r['z']
            elif ev=='pre' and ph=='blind':
                D=rd(R/f'{i}_{b}_blind.npz');W=rd(R/f'{i}_{b}_weights.npz');pending={};states={};data={}
                for k in K:
                    idx=np.array([j for j,q,n in asks[k]]);wt=np.array([1/(q*n) for j,q,n in asks[k]])
                    u=np.array([B.utility(*[receipts[A['root'][j]][a] for a in (0,1)],A['goal'][j]) for j in idx])
                    y=(1-2*A['orig'][idx].astype(int))*u;h=A['h'][idx].astype(float);l=A['l'][idx]
                    wf=W[k][5];wi=W[k][0];d=(wf-wi)@V
                    pred=softmax(l+h@wf,axis=1)@V;v=(wt/C['ridge'])*(y-pred)
                    neutral=(h[u==0].T@v[u==0]);signed=(h[u!=0].T@v[u!=0]);exact=neutral+signed
                    ref=A['h'][A['ok']].mean(0,dtype=float)@d;dd=D['h'].astype(float)
                    err=abs(dd@(d-exact)).max();assert err<7.e-5
                    mi=D['l']@V+dd@(wi@V);mf=D['l']@V+dd@(wf@V);switch=D['ok']&((mi>0)!=(mf>0))
                    # Observable membership is based on the entire actual historic catalogue, without label filtering.
                    arc=rd(HIST/f'{i}_{b}_{k}_6.npz');nc=len(arc['Ws'])+1
                    def unanim(P):
                        m=np.unpackbits(P[k],axis=1,count=nc,bitorder='little').astype(bool);return (m==m[:,[0]]).all(1)
                    nov=unanim(D);ha=unanim(A)
                    js=np.flatnonzero(switch);ns=dd@neutral;ss=dd@signed
                    ai=D['orig']^(D['ok']&(mi>0));af=D['orig']^(D['ok']&(mf>0))
                    condshift=dd@d-ref;sample0=np.count_nonzero(ha[idx]);sg0=np.count_nonzero(ha[idx]&(u!=0))
                    amounts.append(dict(source=i,bout=b,k=k,outside_drawn=int(sample0),outside_signed=int(sg0),inside_drawn=36-int(sample0),inside_signed=int(np.count_nonzero(u))-int(sg0),common_bias=float(ref),max_margin_reconstruction_error=float(err)))
                    for j in js:
                        rid=int(D['root'][j]);pending[rid]={}
                        zz=((mi[j]+ns[j]>0)!=(mi[j]>0));sp=((mi[j]+ss[j]>0)!=(mi[j]>0))
                        cat=('both' if sp else 'neutral_only') if zz else ('signed_only' if sp else 'neither')
                        data[k,rid]=dict(novel=bool(nov[j]),common_sufficient=bool((mi[j]+ref>0)!=(mi[j]>0)),gradient_partition=cat,
                            orientation=int(af[j])-int(ai[j]),goal=int(D['goal'][j]),marginI=float(mi[j]),common=float(ref),conditional=float(condshift[j]))
            elif ev=='path' and ph=='blind' and r['r'] in pending:pending[r['r']][int(r['slot'] is not None)]=r['z']
            elif ev=='bout_end':
                for (k,rid),v in data.items():
                    zz=pending[rid];assert zz.keys()=={0,1};rel=v['orientation']*B.utility(zz[0],zz[1],v['goal'])
                    rows.append(dict(source=i,bout=b,k=k,root=rid,**v,net=rel))
                b+=1
    return rows,amounts
def write(name,rows):
    with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert read(O/'account.json')['complete'];st=time.monotonic()
    with ProcessPoolExecutor(max_workers=C['workers']) as ex:out=list(ex.map(work,C['sources']))
    rows=[r for rr,_ in out for r in rr];samples=[r for _,ss in out for r in ss];write('margin_witnesses',rows);write('discovery_coverage',samples)
    res={}
    def totals(rr):return dict(changed=len(rr),better=sum(r['net']>0 for r in rr),worse=sum(r['net']<0 for r in rr),net=sum(r['net'] for r in rr))
    stats=read(O/'summary.json')
    for k in K:
        rr=[r for r in rows if r['k']==k];s=[r for r in samples if r['k']==k];rs={}
        for n,nnn in [('all',rr),('outside_catalog',[r for r in rr if r['novel']]),('inside_catalog',[r for r in rr if not r['novel']])]:
            rs[n]=dict(total=totals(nnn),common_suffices=totals([r for r in nnn if r['common_sufficient']]),requires_conditional=totals([r for r in nnn if not r['common_sufficient']]),
                gradients={key:totals([r for r in nnn if r['gradient_partition']==key]) for key in ['neutral_only','signed_only','both','neither']})
        assert rs['all']['total']['net']==stats[k]['fit36']['policy']['raw:whole']['vsI'] and rs['outside_catalog']['total']['net']==stats[k]['fit36']['novelty']['net']
        rs['practice_mix']={key:sum(r[key] for r in s) for key in ('outside_drawn','outside_signed','inside_drawn','inside_signed')}
        rs['margin_error']=max(r['max_margin_reconstruction_error'] for r in s);res[k]=rs
    save(O/'margin_diagnosis.json',dict(posthoc=True,seconds=time.monotonic()-st,results=res))
if __name__=='__main__':main()
