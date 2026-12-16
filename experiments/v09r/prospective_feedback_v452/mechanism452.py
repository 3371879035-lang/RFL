"""Paired, fixed-rival prediction and policy routing readout; no fitting or environment calls."""
from pathlib import Path
import numpy as np,json,argparse
from report452 import ci,ARMS,BUD
def main(o):
    raw=[]
    for folder in sorted(o.glob('field_*')):
        if not folder.is_dir():continue
        for sh in json.loads((folder/'manifest.json').read_bytes())['shards']:
            with np.load(folder/sh['file'],allow_pickle=False) as z:
                if 'root' in z:raw.append(dict(z))
    z={k:np.concatenate([x[k] for x in raw]) for k in raw[0]};R=z['root'];P=z['policy'];Y=z['Y'];F=z['fore'];meta=z['meta']
    i,j=map(ARMS.index,['rival_paid','paid_fixed'])
    rv=(1-P[:,i,2,None]/BUD)*Y[:,i]-(1-P[:,j,2,None]/BUD)*Y[:,j];a=F[:,6];b=F[:,7];actual=F[:,8]
    assert np.allclose(rv.mean(1),actual)
    def signcounts(x):return [int(sum(x>0)),int(sum(x==0)),int(sum(x<0))]
    def direction(m,target):
        ht=np.sign(target);ac=np.sign(a);bc=np.sign(b);old=bc==ht;new=ac==ht
        return dict(n=int(sum(m)),roots=len(set(R[m])),correct_conditional=int(sum(m&new)),correct_marginal=int(sum(m&old)),wrong_to_right=int(sum(m&~old&new)),right_to_wrong=int(sum(m&old&~new)),
            signs=signcounts(target[m]),paired_marginal_minus_conditional_mse=ci((b[m]-target[m])**2-(a[m]-target[m])**2,R[m]))
    # Integer numerators distinguish an actual tie from arithmetic cancellation.
    dnum=(BUD-P[:,i,2,None])*Y[:,i].astype('i8')-(BUD-P[:,j,2,None])*Y[:,j].astype('i8')
    half1=dnum[:,:16].sum(1);half2=dnum[:,16:].sum(1);full=dnum.sum(1);nz=full!=0
    agree=(np.sign(half1)==np.sign(half2))&(half1!=0)
    different=P[:,i,1]!=P[:,j,1];exact=full/(32*BUD);assert np.allclose(exact,actual)
    who={};fg=ARMS.index('forced_plan');stop=ARMS.index('direct');on=P[:,ARMS.index('self'),6]>=0
    for nm,sb in [('all',np.ones(len(R),bool)),('accepted',on),('rejected',~on)]:
        out={}
        for name in ['direct','paid_fixed','forced_ordinary','paid_direct']:
            k=ARMS.index(name);yval=Y[:,fg].astype('i8')-Y[:,k];jf=((BUD-P[:,fg,2,None])*Y[:,fg].astype('i8')-(BUD-P[:,k,2,None])*Y[:,k].astype('i8')).sum(1)
            dy=yval.sum(1);m=sb&(P[:,fg,1]!=P[:,k,1])
            out[name]=dict(J_signs=signcounts(jf[sb]),future_signs_when_final_different=signcounts(dy[m]),different_final=int(sum(m)),actual_delta_J_x1000=ci(1000*jf[sb]/(BUD*32),R[sb]))
        who[nm]=out
    res=dict(n=len(R),nonzero_rival=direction(nz,exact),rival_nonzero_with_changed_deployment=direction(nz&different,exact),rival_nonzero_same_deployment=direction(nz&~different,exact),
        same_nonzero_direction_in_both_halves=direction(agree,exact),both_future_halves_zero=int(sum((half1==0)&(half2==0))),other_half_patterns=int(sum(~agree&((half1!=0)|(half2!=0)))),
        on_actual_receipt_changed_preplanned_nominee=int(sum(meta[:,8]!=meta[:,5])),paired_outcomes=who)
    with (o/'mechanism.json').open('x',encoding='utf8') as f:json.dump(res,f,ensure_ascii=False,indent=2)
    print('rival sign transitions',res['nonzero_rival'],'repeatable',res['same_nonzero_direction_in_both_halves'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('dir',type=Path);main(ap.parse_args().dir)
