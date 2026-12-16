"""Post-hoc, descriptive only: which same streams changed the choice to buy after two more hours?"""
from pathlib import Path
import numpy as np,json
P=Path(__file__).resolve().parent
def run():
    rs=[]
    for d in sorted((P.parent/'long_feedback_v457'/'run_8h_20261211').glob('field_[0-9][0-9][0-9]')):
        for r in json.loads((d/'manifest.json').read_text('utf8'))['shards']:
            if r['rows']:
                with np.load(d/r['file']) as z:rs.append({k:z[k] for k in ['acts','yb','vd','by','roots','switch']})
    z={k:np.concatenate([r[k] for r in rs]) for k in rs[0]}; a=z['acts']; s6=a[:,3,3];s8=a[:,4,3];idx=np.arange(len(a))
    def value(ad):return 500*(z['yb'][idx,ad[:,5].astype(int)].mean(-1)+(ad[:,9]>0)*z['by'].mean(-1))
    out={};g6=s6[:,1]>=0;g8=s8[:,1]>=0;good=((z['vd'].sum(-1)>0)&(z['yb'].sum(-1)>0)).any(1)
    for label,sel in [('new8',g8&~g6),('dropped8',~g8&g6),('both',g8&g6),('neither',~g8&~g6)]:
        d={'rows':int(sel.sum()),'A_gated_benefit_possible':int((sel&good).sum())}
        for hour,t in [('6',3),('8',4)]:
            self,blind,force,uf=a[:,t,3],a[:,t,4],a[:,t,7],a[:,t,8]
            for nm,aa,bb in [('autonomous',self,blind),('forced',force,uf)]:
                delta=value(aa)-value(bb);d[hour+'h_'+nm]=dict(nom_changed=int((sel&(aa[:,3]!=bb[:,3])).sum()),good=int((sel&(delta>0)).sum()),harm=int((sel&(delta<0)).sum()),tied=int((sel&(delta==0)).sum()))
        out[label]=d
    path=P/'previous_6h_8h_readback.json'
    path.write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out))
if __name__=='__main__':run()
