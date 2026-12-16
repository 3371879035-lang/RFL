"""Exact expected consequence of acting on a pretrial imagined receipt; logged physical reality stays untouched."""
from arena458 import *
from report456 import join,bounds
import json
def run(out):
    z,g=join(out,'field');n=len(g);lookup={(int(root),int(k)):i for i,(root,k) in enumerate(zip(z['roots'][:,0],z['switch']))}
    Y=z['yb'].mean(-1);vd=z['vd'].sum(-1)>0;vf=z['vfee'].sum(-1);bv=z['bv'].sum(-1)>0;by=z['by'].mean(-1);wanted=z['wantB']>0
    names=['credit','old','masked','ordinary','slot_credit','slot_old','slot_ordinary'];ans={k:np.zeros((n,5)) for k in names};seen=set()
    for d in sorted(out.glob('field_[0-9][0-9][0-9]')):
        for rec in p.rd(d/'manifest.json')['shards']:
            raw=d/('raw_%d.jsonl.gz'%rec['i'])
            assert p.dig(raw)==rec['raw']
            with gzip.open(raw,'rt',encoding='utf8') as f:
                for line in f:
                    if not line.startswith('["prospective",'):continue
                    _,row=json.loads(line);key,q=row[:2]
                    root,cond,nm=key
                    if nm not in ans or q<0:continue
                    i=lookup[root,cond];ix=ARM.index(nm);rr=z['acts'][i,ix];key=(i,nm)
                    assert key not in seen and rr[1]==q;seen.add(key)
                    _,_,_,seal,read,pr,lk,tabl=row
                    probs=np.array(pr)@np.array(lk);assert read and abs(probs.sum()-1)<2.e-5
                    probs/=probs.sum();tb=np.array(tabl,dtype=int);sym=int(rr[12]);assert tb[sym]==rr[3] and seal==rr[2]
                    cash=BUD-z['prefix'][i]-rr[6];a=np.arange(4) if cash>=168 else np.zeros(4,dtype=int)
                    dep=a*vd[i,a];b=(cash-vf[i,a]>=168)&wanted[i]&bv[i];u=500*(Y[i,dep]+b*by[i]);expected=probs@u[tb]
                    got=u[tb[sym]];no=u[seal];Pchange=probs[tb!=seal].sum()
                    ans[nm][i]=got-no,got-expected,expected-no,Pchange,float(tb[sym]!=seal)
    report={}
    for nm,v in ans.items():
        sel=(z['full_queue']>0) if nm.startswith('slot') else np.ones(n,bool);rr=z['acts'][:,ARM.index(nm)]
        asked=rr[:,1]>=0;assert sum((i,nm) in seen for i in np.flatnonzero(asked))==asked.sum()
        assert np.allclose(v[:,0],v[:,1]+v[:,2])
        report[nm]=dict(eligible=int(sel.sum()),asked=int(asked.sum()),observed_minus_sealed=bounds(v[sel,0],g[sel]),
          observed_minus_imagined=bounds(v[sel,1],g[sel]),imagined_minus_sealed=bounds(v[sel,2],g[sel]),
          forecast_pr_action_changes=float(v[asked,3].mean()) if asked.any() else None,observed_pr_action_changes=float(v[asked,4].mean()) if asked.any() else None)
    p.wr(out/'observed_vs_imagined.json',report);print(p.enc(report),flush=True)
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]).resolve())
