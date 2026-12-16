"""Post-hoc frozen blind diagnostic: did the accumulated evidence fix decisions or chiefly change confidence?
No optimization or new arena calls. All eligible alternatives were run before this analysis was conceived.
Also count all-heads-agree-but-wrong and a conservative finite-sample collision floor for the exact deployed input.
"""
from arena370 import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
O=R/'report'
def worker(i):
    b=read(R/'exit.json')['waves'];p=rd(R/f'{i}_{b}_blind_predict.npz');z=rd(R/f'{i}_{b}_blind_frame.npz');ix=np.flatnonzero(z['ok'])
    loc={int(z['root'][j]):ii for ii,j in enumerate(ix)};out=np.full((len(ix),2),-1,int)
    with gzip.open(R/f'{i}_{b}_final.jsonl.gz','rt',encoding='utf8') as ff:
        for line in ff:
            r=json.loads(line)
            if r['ev']=='path' and r['r'] in loc:out[loc[r['r']],int(r['slot'] is not None)]=r['z']
    assert (out>=0).all();u=np.array([B.utility(a,b,g) for (a,b),g in zip(out,z['goal'][ix])]);y=(1-2*z['orig'][ix].astype(int))*u
    rr=[];ag={};seen=defaultdict(lambda:[0,0,0])
    for n,j in enumerate(ix):
        key=(z['h'][j].tobytes(),z['l'][j].tobytes(),bool(z['orig'][j]),int(z['goal'][j]))
        seen[key][y[n]+1]+=1
    cnt=np.array(list(seen.values()));alias=dict(eligible=len(ix),patterns=len(cnt),repeated_patterns=int((cnt.sum(1)>1).sum()),contradictory_patterns=int(((cnt[:,0]>0)&(cnt[:,2]>0)).sum()),same_input_error_floor=int(np.minimum(cnt[:,0],cnt[:,2]).sum()))
    for k in K:
        pp=p[k];direction=pp[:,:,2]/(pp[:,:,2]+pp[:,:,0]);flip=direction>.5;non=y!=0;correct=flip==(y==1)[:,None]
        def summary(cols):
            same=(flip[:,cols]==flip[:,cols[0],None]).all(1)
            return dict(eligible=len(ix),informative=int(non.sum()),I_wrong=int((non&~correct[:,0]).sum()),agree=int(same.sum()),agree_informative=int((same&non).sum()),agree_wrong=int((same&non&~correct[:,cols[0]]).sum()))
        for label,cols in [('I_and_three_portfolios',[0]+[LABEL.index(m+'/portfolio') for m in METHOD]),('all',list(range(len(LABEL))))]:
            ag[k+'/'+label]=summary(cols)
        for nm,ref in [('direction_info/portfolio','I'),('direction_info/factor','I'),('direction_info/factor','direction_info/reset'),('joint_info/portfolio','I'),('uniform/portfolio','I')]:
            a,b=LABEL.index(nm),LABEL.index(ref);s0=np.where(y==1,direction[:,b],1-direction[:,b]);s1=np.where(y==1,direction[:,a],1-direction[:,a]);gain=np.log(s1)-np.log(s0)
            for label,g in [('kept_correct',correct[:,a]&correct[:,b]),('kept_wrong',~correct[:,a]&~correct[:,b]),('fixed',correct[:,a]&~correct[:,b]),('spoiled',~correct[:,a]&correct[:,b])]:
                m=non&g;rr.append(dict(source=i,k=k,name=nm,ref=ref,group=label,n=int(m.sum()),saved_sign_nats=float(gain[m].sum())))
    return rr,ag,alias
def main():
    with ProcessPoolExecutor(max_workers=8) as ex:outs=list(ex.map(worker,C['sources']))
    rows=[r for rr,_,_ in outs for r in rr]
    with (O/'blind_boundary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    ag={k:{d:sum(aa[k][d] for _,aa,_ in outs) for d in v} for k,v in outs[0][1].items()};alias={k:sum(s[k] for _,_,s in outs) for k in outs[0][2].keys()};tot=defaultdict(lambda:dict(n=0,saved_sign_nats=0.))
    for r in rows:
        a=tot[':'.join(r[k] for k in ('k','name','ref','group'))];a['n']+=r['n'];a['saved_sign_nats']+=r['saved_sign_nats']
    save(O/'blind_boundary.json',dict(posthoc=True,aliases=alias,agreement=ag,sign_nats=tot))
if __name__=='__main__':main()
