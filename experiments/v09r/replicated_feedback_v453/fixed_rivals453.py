"""Checkpoints only make forecasts on the final policy's pre-named question, rivals, and identical actual receipts."""
from model453 import *
from readback453 import rd,digest,bodies
from arena449 import catalogue,unpack
from report453 import ci
from types import SimpleNamespace
import sys,json
def main(o,control=None):
    ev=[json.loads(s) for s in (o/'events.jsonl').read_text(encoding='utf8').splitlines()]
    mid=next((z for z in ev if z['phase']=='train' and 'windows' in z and z['seconds']>=900),None)
    files=[('initial',o/'ck'/'initial.pt',0)]
    if mid:files.append(('mid',o/'ck'/f"w{mid['windows']-1:03}.pt",mid['seconds']))
    files.append(('final',o/'ck'/'final.pt',rd(o/'train_done.json')['seconds']))
    if control is not None:
        cc=rd(control/'done.json');assert cc['parent']==digest(o/'ck'/'final.pt') and cc['shadow']==digest(control/'marginal_final.pt')
        files.append(('marginal_fit',control/'marginal_final.pt',rd(o/'train_done.json')['seconds']))
    nets={k:load(f) for k,f,_ in files};met={k:[] for k in nets};hashes={k:dict(sha=digest(f),train_seconds=t) for k,f,t in files};common=[];agent=v.pairs_and_models()[0]
    for folder in sorted(o.glob('field_???')):
        for sh in rd(folder/'manifest.json')['shards']:
            with np.load(folder/sh['file'],allow_pickle=False) as z:
                if 'root' not in z:continue
                rt=z['root'];obs=z['o'];py=z['pair_y'];base=z['pt0'];cond=z['pt']
            for i,r in enumerate(bodies(folder/f"raw_{sh['i']}.jsonl.gz")):
                s=r['src'];v0=r['prior'];old,legal=catalogue(s);F=old[v0['F']];X=np.asarray(v0['X'],'f4');aa=p.feat(s['r'],F,old,legal,s['g']);H0=agent.begin(X,aa,F,legal);xn=(X-agent.bank['mx'])/agent.bank['sx']
                pp=next(z for k,z in r['records'] if k=='before453');first=pp['first'];_,which,rec=next(z for k,z in r['records'] if k=='receipt' and z[0]==100)
                ref,rr=unpack(rec);dd=p.dy(ref,rr,s['g'],F,first);proc=p.process(rr[F],rr[first],s['r']);sym=H0.symbol(proc,dd);fee=p.price(ref,rr,F,first)
                assert first==which and F==pp['F'] and fee==pp['spent'] and rt[i]==r['key'][0]
                w=H0.update(H0.w,first,sym,'full');h=np.r_[np.arcsinh(xn),w,np.eye(30)[sym],fee/42,int(s['g'])&1,int(bool(int(s['g'])&2))].astype('f4')
                E=Expanded(SimpleNamespace(j=None,F=F,legal=legal),s,rr[F]);assert pp['ids']==list(E.ids)
                prior=(w@H0.yv.reshape(len(w),-1)).reshape(16,5);avg=prior[legal&(np.arange(16)!=F)].mean(0)
                lp=np.log(np.stack([prior[a] if a<16 else avg for a in E.ids]).clip(1e-7)).astype('f4')
                m=pp['main'];q,rv,fx=[E.pos[m[k]] for k in ('q','riv','fix')];oo=obs[i];truth=(py[i,0]-py[i,1]).mean();common.append([rt[i],truth])
                for key,net in nets.items():
                    w1,L,y,_=atoms(net,h,E,lp);qL=L[q];mu=(y[rv]-y[fx])@Y;p0=float(w1@mu);po=w1@qL
                    w2=(w1[:,None]*qL[:,oo]).T/po[oo,None];after=w2@mu;nextp=w2@qL
                    n0=-np.log(po[oo].clip(1e-15)).mean();n1=-np.mean([np.log(max(1e-15,nextp[j,k])) for j in range(4) for b,k in enumerate(oo) if j!=b])
                    met[key].append([(p0-truth)**2,((after-truth)**2).mean(),n0,n1,float(np.sign(p0)==np.sign(truth)),float(np.sign(after[0])==np.sign(truth))])
                    if key=='final':assert np.isclose(p0,base[i],atol=3e-7) and np.allclose(after,cond[i],atol=3e-7)
    rt,t=np.array(common).T;rt=rt.astype('i8');nz=t!=0;out={}
    for k,vv in met.items():
        x=np.array(vv);out[k]=dict(prior_mse=ci(x[:,0],rt),receipt_mse=ci(x[:,1],rt),mse_improvement=ci(x[:,0]-x[:,1],rt),observation_nll=ci(x[:,2],rt),next_observation_nll=ci(x[:,3],rt),
            sign_correct=[int(x[nz,4].sum()),int(x[nz,5].sum())])
    a=np.array(met['initial']);b=np.array(met['final'])
    rs=dict(cases=len(t),roots=len(set(rt)),fixed_rival_nonzero=int(nz.sum()),checkpoints=hashes,scores=out,initial_minus_final_conditional_mse=ci(a[:,1]-b[:,1],rt),
            scope='Forecasts only on the final teacher-independent field rivals and questions. Earlier checkpoints did not choose or execute these policies.')
    if control is not None:
        sh=np.array(met['marginal_fit']);rs['marginal_fit_minus_main']=dict(prior_mse=ci(sh[:,0]-b[:,0],rt),conditional_mse=ci(sh[:,1]-b[:,1],rt),
            next_observation_nll=ci(sh[:,3]-b[:,3],rt),receipt_specific_mse_gain_main_minus_control=ci((b[:,0]-b[:,1])-(sh[:,0]-sh[:,1]),rt))
    with (o/'fixed_rival_checkpoints.json').open('x',encoding='utf8') as f:json.dump(rs,f,indent=2)
    print(json.dumps(out))
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve() if len(sys.argv)>2 else None)
