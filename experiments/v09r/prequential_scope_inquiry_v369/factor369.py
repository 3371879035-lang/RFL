"""Post-hoc decomposition of the archived proper score. No fitting/selection or new simulation."""
from arena369 import *
from collections import defaultdict
import json
O=R/'report'
def one(i):
    out=defaultdict(lambda:np.zeros(6));b=0
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);ev=r['ev']
            if ev=='pre' and r['ph']=='blind':
                z=rd(R/f'{i}_{b}_blind_frame.npz');p=rd(R/f'{i}_{b}_blind_pred.npz');ix=np.flatnonzero(z['ok']);loc={int(z['root'][j]):ii for ii,j in enumerate(ix)};ends=np.full((len(ix),2),-1,int)
            elif ev=='path' and r['ph']=='blind' and r['r'] in loc:ends[loc[r['r']],int(r['slot'] is not None)]=r['z']
            elif ev=='finished' and r['ph']=='blind':
                assert np.all(ends>=0);u=np.array([B.utility(a,h,g) for (a,h),g in zip(ends,z['goal'][ix])]);y=1+(1-2*z['orig'][ix].astype(int))*u;v=y!=1
                for k in K:
                    for tag in ['I','conditional','equal','adaptive/post48','adaptive/flat48','adaptive/wrong48','random/post48']:
                        a=p[k][ix,LABEL.index(tag)];nz=a[:,0]+a[:,2];q=a[:,2]/nz;actual=np.where(v,nz,a[:,1]);dirprob=np.where(y==2,q,1-q)
                        out[k,tag]+=np.array([len(y),v.sum(),-np.log(actual).sum(),-np.log(dirprob[v]).sum(),(np.sign(q-.5)[v]==y[v]-1).sum(),-np.log(a[np.arange(len(y)),y]).sum()])
                b+=1
    return dict(out)
def main():
    with ProcessPoolExecutor(max_workers=8) as ex:arr=list(ex.map(one,C['sources']))
    s={}
    for ky in arr[0]:
        n,m,occ,sgn,correct,all0=sum(d[ky] for d in arr);assert abs(occ+sgn-all0)<1.e-6
        s['/'.join(ky)]=dict(eligible=int(n),nonneutral=int(m),occ_nll=occ/n,sign_nll=sgn/m,acc_sign=correct/m,full_nll=all0/n)
    save(O/'factor.json',s)
if __name__=='__main__':main()
