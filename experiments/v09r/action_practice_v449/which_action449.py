"""A non-tie can mean a worse programme. Check its sign AND whether it changes the next nominee at equal price."""
from analyze449 import *
def main():
    d=read('field',('rt','F','Y','nom','fin','ns','cost'));Y=d['Y'].mean(1);n=len(Y);ix=np.arange(n);cl=Roots(d['rt']);labs=['self','ordinary_same_count','ordinary'];tr={k:[] for k in labs};i=-1
    for sh in rd(ROOT/'field'/'done.json')['shards']:
        with gzip.open(ROOT/'field'/('raw_%d.jsonl.gz'%sh['i']),'rb') as f:
            for line in f:
                if not line.startswith((b'["admit449",',b'["sign449",',b'["read449",')):continue
                k,x=json.loads(line)
                if k=='admit449':
                    if x[1]['g']:i+=1
                    C={};continue
                arm=x[0]
                if arm not in tr:continue
                if k=='sign449':C[arm,x[1]]=x[3];continue
                _,t,q,delta,s,fee,nom,_=x;c=C[arm,t];un=c['unread_by_real_price'][fee];end=c['terminal_by_real_price'][s%5][fee];pr=np.array(c['prob']).reshape(KZ,5).sum(0);tr[arm].append([i,q,delta,un,nom,end,float(pr@sgn),float(Y[i,q]),float(Y[i,nom]-Y[i,un])])
    assert i+1==n;out={}
    for arm,l in tr.items():
        u=np.asarray(l);j,q,delta,oldp,newp,end=u[:,:6].astype(int).T;ptmu,hold,nm=u[:,6:].T;sw=oldp!=newp;tgr={}
        for label,sel in [('all',np.ones(len(j),bool)),('positive',delta>0),('negative',delta<0),('tie',delta==0)]:
            g=np.where(sel)[0];casecount=np.bincount(j[g],minlength=n);casegain=np.bincount(j[g],weights=1000*nm[g],minlength=n)/np.maximum(1,casecount);g1=np.where(sel&sw)[0]
            tgr[label]=dict(paid=int(len(g)),would_nominate_tested_without_reading=int((sel&(q==oldp)).sum()),kept_immediate_nominee_unchanged=int((sel&~sw).sum()),changed_nominee_beyond_end=int((sel&(newp!=end)).sum()),forecast_test_expected_nonpositive=int((sel&(ptmu<=0)).sum()),actual_tested_negative_on_future=int((sel&(hold<0)).sum()),changed_nominee_better_same_worse=[int(np.sum(mask[g1])) for mask in (nm>0,nm==0,nm<0)],independent_future_delta_of_immediate_nominee_x1000=cl.ci(casegain,casecount>0))
        out[arm]=tgr
    z=dict(utc=time.time(),groups=out,scope='All signed and paid exploration tests from the field; positive/negative means the actually explored candidate better/worse than the incumbent in that single paired trial. Independent ordinary applications score the proposed action, not a claim that a rejected hypothesis was useless or causal.');wr(ROOT/'signs.json',z);print(enc({k:{s:o['paid'] for s,o in v.items()} for k,v in out.items()}))
if __name__=='__main__':main()
