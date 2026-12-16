"""Post-hoc signal inventory. No optimizer, simulator, extra trials, or changes to the field policy."""
import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from readback452 import states, unpack, dy

def add(c,k,b):
    c[k]+=int(b)

def measure(folder):
    train=Counter()
    for path in sorted(folder.glob('actor_*/data_*.npz')):
        with np.load(path,allow_pickle=False) as z:
            if not z.files: continue
            for legal,obs,af,Y,F in zip(z['mask'],z['obs'],z['af'],z['Y'],z['F']):
                # Training future panel covered the union of ALL sealed legal programmes, including F.
                legal=np.flatnonzero(legal);qs=np.flatnonzero(obs>=0)
                actions=af[1+qs][:,legal]
                ch=(actions!=F).any(axis=1)
                vals=Y[actions]-Y[F]
                pos=(vals>0).any(axis=1);neg=(vals<0).any(axis=1)
                assert not ((pos|neg)&~ch).any()
                train['contexts']+=1;train['context_x_q']+=len(qs)
                for k,arr in [('any_verified_alternative',ch),('any_positive_future_vs_carried',pos),
                              ('any_negative_future_vs_carried',neg),('any_nonzero_future_vs_carried',pos|neg)]:
                    train['queries_'+k]+=int(arr.sum());add(train,'contexts_'+k,arr.any())
    field=Counter()
    for path in sorted(folder.glob('field_*/raw_*.jsonl.gz')):
        for r in states(path):
            F=r['pub']['F'];legal=np.flatnonzero(r['pub']['valid']);q=r['pre']['top']
            qs,_,af,*_=r['seal'];af=np.asarray(af)[1+qs.index(q)]
            actions=af[legal];eligible=np.unique(actions[actions!=F]);can=len(eligible)>0
            nn=r['arms']['forced_plan'][1];nf=r['arms']['paid_fixed'][1];nr=r['arms']['rival_paid'][1]
            sgn=[]
            for rec in r['confirm']:
                ref,rr=unpack(rec);sgn.append([dy(ref,rr,r['src']['g'],F,int(j)) for j in legal])
            pref=(np.cumsum(sgn,axis=0)>0).any()
            assert not can or pref
            # Field future was NOT measured for every eligible nominee: do not turn missing programmes into zero.
            field['contexts']+=1;add(field,'any_nominee_would_be_verified',can)
            add(field,'no_verified_nominee_even_though_an_alternative_has_positive_prefix',pref and not can)
            add(field,'no_nominee_has_a_positive_confirmation_prefix',not pref)
            add(field,'any_verified_but_conditional_keeps_carried',can and af[nn]==F)
            add(field,'any_verified_but_both_conditional_and_fixed_keep_carried',can and af[nn]==F and af[nf]==F)
            add(field,'any_verified_but_neither_preregistered_rival_would_be_kept',can and af[nf]==F and af[nr]==F)
            add(field,'conditional_nominee_would_be_kept',af[nn]!=F)
            add(field,'fixed_nominee_would_be_kept',af[nf]!=F)
            add(field,'at_least_one_preregistered_rival_would_be_kept',af[nf]!=F or af[nr]!=F)
            add(field,'conditional_vs_fixed_different_nominee',nn!=nf)
            add(field,'conditional_vs_fixed_different_final',af[nn]!=af[nf])
    assert field['contexts']==sum(field[k] for k in ['any_nominee_would_be_verified',
            'no_verified_nominee_even_though_an_alternative_has_positive_prefix','no_nominee_has_a_positive_confirmation_prefix'])
    assert train['context_x_q']==json.loads((folder/'actor_done.json').read_bytes())['counts']['actual_second_test_pairs']
    assert field['contexts']==json.loads((folder/'field_done.json').read_bytes())['counts']['post_first_cases']
    return dict(actor=train,field=field,scope='Post-hoc opportunity counts on already acquired real receipts. Counts, not independent trials or an oracle score. A positive verification prefix need not predict future reward; a verified alternative need not improve anything. No all-alternative field outcome imputation.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);o=p.parse_args().folder
    out=measure(o);print(json.dumps(out,ensure_ascii=False))
    with (o/'opportunity_readback.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2,ensure_ascii=False)
