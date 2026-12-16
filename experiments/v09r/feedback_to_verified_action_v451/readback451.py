"""Offline check of native receipts. Never imports a learner, starts an episode or updates weights."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,argparse,json,gzip,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'action_practice_v449'))
from arena449 import unpack,dy,price
def read(p):return json.loads(p.read_bytes())
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as s:
        for z in iter(lambda:s.read(2<<20),b''):h.update(z)
    return h.hexdigest()
def rawstream(pth):
    on=False;src=None
    with gzip.open(pth,'rt',encoding='utf8') as f:
        for l in f:
            name,val=json.loads(l)
            # The inherited comparator also emits inner 'source' notes (lists).
            if name=='source' and not on and isinstance(val,dict):src=val
            if name=='public451':
                assert not on;on=True;r=dict(src=src,public=val,receipt={},apps=[],sealed=None,forks=None)
            if not on:continue
            if name=='receipt':
                t,a,pack=val;assert (t,a) not in r['receipt'] and not r['apps']
                r['receipt'][t,a]=pack
            elif name in ('train_forks451','blind_sealed451'):
                assert r['forks'] is None and r['sealed'] is None and not r['apps']
                r['forks' if name=='train_forks451' else 'sealed']=val
            elif name=='apply':
                assert r['forks'] is not None or r['sealed'] is not None
                t,pack=val;assert t==270+len(r['apps']);r['apps'].append(pack)
            elif name=='end_case':
                assert val==r['public'][:2];yield r;on=False
    assert not on
def whole(r):
    F=r['public'][2];g=r['src']['g'];ds={};cs={}
    for (t,a),pack in r['receipt'].items():
        base,actions=unpack(pack);ds[t,a]=dy(base,actions,g,F,a);cs[t,a]=price(base,actions,F,a)
    Y=defaultdict(list)
    for pack in r['apps']:
        b,actions=unpack(pack)
        for a in actions:Y[a].append(dy(b,actions,g,F,a))
    assert all(len(y)==len(r['apps']) for y in Y.values())
    return ds,cs,Y
def seal(st,route,F,ds,cs,ct):
    n,a,c,b,k,s=st;vs=[ds[130+j,n] for j in range(k)]
    assert a==(n if sum(vs)>0 else F) and s==sum(vs) and (k!=0)==(n!=F)
    if route is not None:assert b==sum(cs[100+j,q] for j,q in enumerate(route))
    assert c==b+sum(cs[130+j,n] for j in range(k)) and 0<=c<=252
    ct['checked_seal_rows']+=1;return vs
def check(folder,arms,ct,examples,trsets,blindids,by_src):
    fit=folder.name.startswith('train_');m=read(folder/'manifest.json');recs=m['shards'] if fit else m
    for rec in recs:
        f=folder/rec['file'];raw=folder/f"raw_{rec['i']}.jsonl.gz"
        assert sha(f)==rec['data'] and sha(raw)==rec['raw']
        with np.load(f,allow_pickle=False) as b:z={k:b[k] for k in b.files if k not in ('nX','qX','nB','qB')}
        idx=npair=nnom=0;ct['train_shards' if fit else 'blind_shards']+=1
        for r in rawstream(raw):
            rt,branch,F,*_=r['public'];ds,cs,Y=whole(r);src=r['src']
            assert rt==z['rt'][idx];ct['physical_future_banks']+=1
            if fit:
                assert len(r['apps'])==16;trsets.add(rt)
                q0,q1,_,labels,pairs,sel,ref=r['forks']
                def value(st):return (1-st[2]/252)*np.mean(Y[st[1]])
                refroute=[q1] if q1>=0 else []
                for j,st in labels:
                    seal(st,None,F,ds,cs,ct);target=[float(st[1]!=F),value(st)]
                    assert np.allclose(z['nT'][nnom],target,rtol=1.e-6,atol=1.e-8);nnom+=1
                for j,o,s in pairs:
                    seal(o,refroute+[j],F,ds,cs,ct);seal(s,refroute,F,ds,cs,ct)
                    assert np.allclose(z['qT'][npair],[value(o)-value(s),(o[2]-s[2])/252],rtol=1.e-6,atol=1.e-8);npair+=1
            else:
                assert len(r['apps'])==32
                v,ev,fc=r['sealed'];assert set(v)==set(arms) and list(z['evidence'][idx])==ev
                key=(rt,src['k'],branch,src['w'],src['i'],src['h']);assert key not in blindids;blindids.add(key)
                for j,name in enumerate(arms):
                    (st,q),qs=v[name];seal(st,qs,F,ds,cs,ct)
                    assert list(z['policy'][idx,j])==st+[len(qs),qs[0] if qs else -1,q]
                    assert np.array_equal(Y[st[1]],z['future'][idx,j]);ct['verified_future_values']+=32
                (a,_),seq=v['full'];(m,_),mseq=v['same_questions_masked']
                assert seq==mseq and a[3]==m[3]
                d=float(np.mean(Y[a[1]])-np.mean(Y[m[1]]));bucket=by_src[src['k']]
                bucket['cases']+=1;bucket['with_read']+=bool(seq);bucket['nom_diff']+=(a[0]!=m[0]);bucket['final_diff']+=(a[1]!=m[1])
                if a[1]!=m[1]:
                    s='better' if d>0 else 'worse' if d<0 else 'same'
                    bucket['final_'+s]+=1;bucket[('nom_diff_' if a[0]!=m[0] else 'same_nom_')+s]+=1
                    if s not in examples:
                        examples[s]=dict(root=rt,source=src['k'],branch=branch,F=F,paid=[dict(whole=q,observed=ds[100+j,q],steps=cs[100+j,q]) for j,q in enumerate(seq)],full=dict(n=a[0],final=a[1],verify=[ds[130+j,a[0]] for j in range(a[4])],cost=a[2],future=float(np.mean(Y[a[1]]))),masked=dict(n=m[0],final=m[1],verify=[ds[130+j,m[0]] for j in range(m[4])],cost=m[2],future=float(np.mean(Y[m[1]]))))
            idx+=1
        assert idx==rec['counts'].get('cases',0)
        if fit:
            assert nnom==rec['counts']['nomination_labels'] and npair==rec['counts']['question_pairs']
            ct['train_cases']+=idx;ct['verified_nomination_targets']+=nnom;ct['verified_question_target_pairs']+=npair
        else:ct['blind_cases']+=idx
def blindfolders(o,field):
    return sorted(o.glob('blind_*')) if o==field else [o/'blind_00',*sorted(field.glob('blind_*'))]
def main(o,field):
    s=read(field/'result.json');contract=read(o/'contract.json');tr=s['training']
    assert all(sha(HERE/k)==h for k,h in contract['code'].items()) and sha(o/'ck'/'final.pt')==tr['sha256']
    ct=Counter();examples={};train=set();ids=set();srcs=defaultdict(Counter)
    for d in sorted(o.glob('train_*'))+blindfolders(o,field):
        if d.is_dir():check(d,contract['arms'],ct,examples,train,ids,srcs)
    blindroots={k[0] for k in ids}
    assert len(train)==tr['roots'] and len(blindroots)==s['roots'] and not train&blindroots and len(ids)==s['cases']
    result=dict(verified=dict(ct),training_roots=len(train),blind_roots=len(blindroots),training_blind_overlap=0,mask_intervention_by_source=srcs,examples_first_in_record_order=examples,final_sha256=tr['sha256'])
    with (field/'receipt_readback.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,ensure_ascii=False)
    print(dict(ct),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);a.add_argument('--field',type=Path);v=a.parse_args();main(v.folder.resolve(),(v.field or v.folder).resolve())
