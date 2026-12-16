"""Diagnostic on a fixed fourth probe & a fixed future pair; extra receipts are not free deployment."""
from readback453 import bodies,score,rd
from report453 import ci,np
from pathlib import Path
import sys,json
def main(out):
    rows=[];ex={}
    for d in sorted(out.glob('field_???')):
        for sh in rd(d/'manifest.json')['shards']:
            with np.load(d/sh['file'],allow_pickle=False) as dat:
                if 'root' not in dat:continue
                rt=dat['root'];py=dat['pair_y'];sym=dat['o']
            for i,r in enumerate(bodies(d/f"raw_{sh['i']}.jsonl.gz")):
                a=next(v for k,v in r['records'] if k=='before453');m=a['main'];q=m['q'];F=a['F'];g=r['src']['g']
                obs=[score(v[1],F,g)[q] for k,v in r['records'] if k=='probe'];w=np.array(m['weights']);L=np.array(m['q_likelihood'])
                w/=w.sum();L/=L.sum(1,keepdims=True);dv=np.array(m['rival_mode_mean'])-np.array(m['fixed_mode_mean']);D=py[i,0]-py[i,1]
                truth=float(D.mean());assert [b[0] for b in obs]==list(sym[i]) and rt[i]==r['key'][0];t=sym[i,3];c=a['spent']
                rr=[]
                for k in range(4):
                    pp=w@L;v=float(w@dv);rr.append([v,float(-np.log(max(1e-15,pp[t]))),float(-np.sum(w*np.log(w.clip(1e-100)))),c])
                    if k<3:
                        w=w*L[:,sym[i,k]];w/=w.sum();c+=obs[k][2]
                assert np.isclose(rr[0][0],m['prior'],atol=3e-7) and np.isclose(rr[1][0],m['cond'][sym[i,0]],atol=3e-7)
                flip=bool(np.sign(rr[0][0])!=np.sign(rr[-1][0]))
                lab=None
                if flip and truth!=0 and np.sign(rr[-1][0])==np.sign(truth):lab='toward_measured'
                if flip and truth!=0 and np.sign(rr[0][0])==np.sign(truth):lab='away_from_measured'
                if lab is not None and lab not in ex:ex[lab]=dict(key=r['key'],q=q,observed=sym[i].tolist(),rival=m['riv'],fixed=m['fix'],delta=[z[0] for z in rr],truth=truth)
                rows.append([rt[i],truth,rr])
    rt=np.array([v[0] for v in rows]);y=np.array([v[1] for v in rows]);A=np.array([v[2] for v in rows]);err=(A[:,:,0]-y[:,None])**2
    s={'cases':len(rt),'roots':len(set(rt)),'nonzero':int(sum(y!=0)),'by_number_of_prior_receipts':{},'examples':ex}
    for k in range(4):
        true=np.sign(y);sg=np.sign(A[:,k,0]);a0=np.sign(A[:,0,0]);nz=true!=0
        s['by_number_of_prior_receipts'][k]=dict(fourth_nll=ci(A[:,k,1],rt),fourth_nll_improvement_over_zero=ci(A[:,0,1]-A[:,k,1],rt),
            rival_future_mse=ci(err[:,k],rt),rival_future_mse_gain_over_zero=ci(err[:,0]-err[:,k],rt),
            correct_nonzero=int(sum(nz&(true==sg))),wrong_to_right=int(sum(nz&(a0!=true)&(sg==true))),right_to_wrong=int(sum(nz&(a0==true)&(sg!=true))),
            posterior_entropy=ci(A[:,k,2],rt),actual_steps_through_scout_including_first=ci(A[:,k,3],rt))
    s['scope']='k>1 is a charged reset-fork diagnostic, not an online candidate that passed the 252-step gate.'
    with (out/'sequential_evidence.json').open('x',encoding='utf8') as f:json.dump(s,f,indent=2)
    print(json.dumps(s['by_number_of_prior_receipts']))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
