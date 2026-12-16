"""Post hoc support diagnostic. Actual paid training forks only; halves are never used by the learner."""
from readback451 import rawstream,read,sha
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np,argparse,json
from arena449 import unpack,dy
def block(folder):
    c=Counter();field=read(folder/'manifest.json')['shards']
    for sh in field:
        fp=folder/f"raw_{sh['i']}.jsonl.gz";assert sha(fp)==sh['raw']
        for z in rawstream(fp):
            q0,qfirst,native,_,pairs,sel,ref=z['forks']
            if not pairs:continue
            F=z['public'][2];g=z['src']['g'];Y={}
            for bank in z['apps']:
                bb,rr=unpack(bank)
                for a in rr:Y.setdefault(a,[]).append(dy(bb,rr,g,F,a))
            assert len(z['apps'])==16
            Y={k:np.array(v,'i8') for k,v in Y.items()};start=pairs[0][2];sJ=Y[start[1]]*(252-start[2])
            assert all(s==start for j,t,s in pairs)
            dif=np.stack([Y[t[1]]*(252-t[2])-sJ for j,t,_ in pairs])
            # Exactly as sealed when collecting data. Never pick the best 16-draw target for the actual model.
            dsel=Y[sel[1]]*(252-sel[2])-sJ;half=dif[:,:8].sum(1);last=dif[:,8:].sum(1);total=dif.sum(1)
            top=int(np.argmax(half));hpos=half[top]>0;jp=total>0;changed=np.array([t[1]!=start[1] for j,t,s in pairs])
            rawmean=np.array([(Y[t[1]]-Y[start[1]]).mean() for j,t,s in pairs])
            for tag in ['all','unchanged_prefix' if native else 'explored_prefix']:
                def add(k,v=1):c[tag+'/'+k]+=float(v)
                add('states');add('candidates',len(pairs));add('positive_pairs',sum(jp))
                add('positive_pairs_same_final',sum(jp&~changed));add('positive_pairs_better_external',sum(jp&(rawmean>0)))
                add('states_with_some_positive_observed',bool(jp.any()));add('states_with_some_better_external',bool((rawmean>0).any()))
                add('policy_positive',dsel.mean()>0);add('policy_nonpositive_given_some_positive',jp.any() and dsel.mean()<=0)
                if hpos:
                    add('first8_selected');add('selected_next8_positive',last[top]>0);add('selected_next8_tied',last[top]==0);add('selected_next8_negative',last[top]<0)
                    add('first8_selected_total',half[top]/(252*8));add('next8_matched_total',last[top]/(252*8))
                    add('selected_next8_raw_better',(Y[pairs[top][1][1]][8:]-Y[start[1]][8:]).mean()>0)
    return dict(c)
def main(o,f):
    cc=Counter()
    with ProcessPoolExecutor(4) as ex:
        for c in ex.map(block,sorted(o.glob('train_*'))):cc.update(c)
    got={t:{k.split('/',1)[1]:v if k.endswith('_total') else int(v) for k,v in cc.items() if k.startswith(t+'/')} for t in ['all','unchanged_prefix','explored_prefix']}
    assert got['all']['candidates']==read(o/'training.json')['counts']['question_pairs']
    out=dict(after_results=True,training_only=True,definition='Same observed first receipt. Tested subset of legal questions, stage-specific evolving policy. A different selected question was not necessarily useful outside this state; maximizing over sixteen is descriptive only. Conditional first eight then last eight is a trajectory diagnostic, not independent training seeds.',groups=got)
    assert got['all']['positive_pairs']==read(o/'training.json')['counts']['paireffect_positive']
    with (f/'opportunity_exact.json').open('x',encoding='utf8') as z:json.dump(out,z,ensure_ascii=False,indent=2)
    print(json.dumps(got),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('training',type=Path);p.add_argument('field',type=Path);a=p.parse_args();main(a.training,a.field)
