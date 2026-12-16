"""Link fresh receipts to the pre-existing nominee, pre- and post-receipt forecast; no new interaction."""
from pathlib import Path
import json,gzip,numpy as np,sys
from readback453 import digest,score,rd
def main(parent,follow):
    gt={};arr={}
    for folder in sorted(parent.glob('field_???')):
        for sh in rd(folder/'manifest.json')['shards']:
            with gzip.open(folder/f"raw_{sh['i']}.jsonl.gz",'rt',encoding='utf8') as ff:
                for line in ff:
                    if line.startswith('["source453",'):s=json.loads(line)[1]
                    if line.startswith('["case453",'):gt[tuple(json.loads(line)[1])]=s['g']
            with np.load(folder/sh['file']) as z:
                if not z.files:continue
                for j,rt in enumerate(z['root']):
                    key=(int(rt),str(z['k'][j]),*map(int,z['loc'][j]));ids=[int(z['rival'][j]),int(z['fixed'][j])]
                    if not any(n>=16 for n in ids):continue
                    i=next(i for i,a in enumerate(ids) if a>=16)
                    x=z['policy'][j,0];arr[key]=(ids[i],float(z['yd0'][j,i]@np.arange(-2,3)),float(z['yd'][j,0,i]@np.arange(-2,3)),
                        int(x[0]),int(x[1]),float(z['pair_y'][j,i].mean()))
    rows=[];seen=set()
    for sh in rd(follow/'shards.json'):
        pp=follow/f"recheck_{sh['i']}.jsonl.gz";ll=follow/f"labels_{sh['i']}.json";assert digest(pp)==sh['raw'] and digest(ll)==sh['labels'];labels=rd(ll);j=0
        with gzip.open(pp,'rt',encoding='utf8') as ff:
            for line in ff:
                tag,v=json.loads(line)
                if tag=='before_new_tapes':
                    e=labels[j];key=tuple(v['key']);assert key==tuple(e['key']) and key not in seen;seen.add(key)
                    n,pre,post,bought,nom,orig=arr[key];F=e['F'];old=e['other'];g=gt[key];assert n==e['n'] and np.isclose(pre,e['pred']) and np.isclose(orig,e['prior']);c=int(v['receipts_cost']);cc=[];ys=[]
                if tag=='new_confirmation':
                    t,raw=v;assert t==600+len(cc);cc.append(score(raw,F,g))
                if tag=='sealed_new_tapes':
                    assert len(cc)==4
                    for i,a in enumerate([n,old]):
                        ds=[x[a][1] for x in cc] if F!=a else [0]*4
                        assert e['confirm'][i]==ds and e['kept'][i]==(a if sum(ds)>0 else F)
                        assert e['cost'][i]==c+(sum(x[a][2] for x in cc) if F!=a else 0)
                    assert v==[e['kept'],e['cost']]
                if tag=='new_future':
                    t,raw=v;assert t==700+len(ys);ys.append(score(raw,F,g))
                if tag=='end_new_tapes':
                    assert len(ys)==32 and list(key)==v
                    for i,a in enumerate((n,old)):assert [x[a][1] for x in ys]==e['y'][i]
                    rows.append(dict(key=list(key),initial=orig,independent=float(np.mean(e['y'][0])),passed=e['kept'][0]==n,pre=pre,post=post,originally_asked=bought>=0,originally_nominated=nom==n,other_was_carried=old==F))
                    j+=1
            assert j==len(labels)
    assert seen==set(arr);out=dict(eligible=len(arr),bound=len(rows),verification_per_candidate=4,independent_future_per_candidate=32,other_was_carried=sum(r['other_was_carried'] for r in rows))
    for k,group in [('old_positive',[r for r in rows if r['initial']>0]),('repeat_positive_and_passed',[r for r in rows if r['initial']>0 and r['independent']>0 and r['passed']]),('fresh_positive',[r for r in rows if r['independent']>0])]:
        out[k]=dict(n=len(group),roots=len(set(r['key'][0] for r in group)),pred_negative_pre=sum(r['pre']<0 for r in group),pred_negative_after_shadow_receipt=sum(r['post']<0 for r in group),
             purchased=sum(r['originally_asked'] for r in group),nominated=sum(r['originally_nominated'] for r in group))
    out['initial_positive_cases']=[r for r in rows if r['initial']>0]
    with (follow/'primary_link.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
    print({k:v for k,v in out.items() if k!='initial_positive_cases'})
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
