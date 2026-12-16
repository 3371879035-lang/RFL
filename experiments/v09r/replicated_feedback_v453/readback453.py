"""Verify the new trial chain against archived executed trajectories. Does not simulate or train."""
import json,gzip,sys,hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
def rd(f):return json.loads(f.read_bytes())
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as v:
        for z in iter(lambda:v.read(1048576),b''):h.update(z)
    return h.hexdigest()
def bodies(path):
    rr=None;s=None;ready={}
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f:
            k,v=json.loads(line)
            if k=='source453':s=v;ready={}
            elif k=='ready' and v[1]==1:ready[v[0]]=v[2]
            elif k=='case453':assert rr is None;rr={'key':v,'src':s,'prior':ready[v[-1]],'records':[]}
            elif rr is not None:
                if k=='end453':
                    assert v==rr['key']
                    if any(t=='before453' for t,u in rr['records']):yield rr
                    rr=None
                elif k in {'before453','receipt','probe','target','nominated453','confirm','seal451','sealed453','future'}:rr['records'].append((k,v))
    assert rr is None
def unpack(v):
    f,m,rows=v;return f,{int(k):rows[j] for k,j in m.items()}
def effect(b,f,g):return int(not(f&~b) and bool(b&~f&g))-int(bool(f&~b))
def score(z,F,g):
    ref,rows=unpack(z);fb,fa,ft=rows[F];b=ref['bit']
    outs={}
    for k,(b0,cmd,tr) in rows.items():
        d=effect(b0,b,g)-effect(fb,b,g)
        st=[p[0][1:9] for p in tr]!=[p[0][1:9] for p in ft]
        ac=[p[2] for p in tr]!=[p[2] for p in ft]
        sym=(3 if st else 2 if ac else int(cmd!=fa))*5+d+2
        outs[k]=(sym,d,int(ref['steps']+len(fa)+(0 if k==F else len(cmd))))
    return outs
def shard(arg):
    path,manifest,phase,names=arg;data=path/manifest['file'];raw=path/f"raw_{manifest['i']}.jsonl.gz"
    assert digest(data)==manifest['data'] and digest(raw)==manifest['raw']
    ct=Counter();roots=set();ex={};i=0;updates=[];opp=Counter()
    with np.load(data,allow_pickle=False) as zz:
        z={k:zz[k] for k in zz.files if k not in {'h','x','lp','qx'}}
    for r in bodies(raw):
        k0=r['key'];s=r['src'];seq=[k for k,_ in r['records']]
        def at(k):return [v for u,v in r['records'] if u==k]
        key=r['key'];roots.add(key[0]);assert key[:2]==[s['root'],s['k']]
        pre=at('before453')[0];F=pre['F'];g=s['g'];assert seq.index('before453')<seq.index('probe')
        initial=[v for v in at('receipt') if v[0]==100];assert len(initial)==1
        t,a,pack=initial[0];assert t==100 and a==pre['first'] and seq.index('receipt')<seq.index('before453')
        fee=score(pack,F,g)[a][2];assert fee==pre['spent']
        f,roll=unpack(pack);fpath=roll[F][1];times={t for t,*_ in s['r']}
        opts={(t,int(from_),to) for arr in [s['original']['sub'],fpath] for t,from_ in enumerate(arr) for to in range(4)
            if t>=4 and t not in times and to!=from_ and (t!=4 or s['early_legal'][to])}
        programs={n:v for n,v in zip(pre['ids'],pre['programs'])};carry=programs[F]
        assert {tuple(v[-1]) for n,v in programs.items() if n>=16}==opts
        assert all(v[:2]==carry and len(v)==3 for n,v in programs.items() if n>=16)
        probe=at('probe');assert [u[0] for u in probe]==[101,102,103,104]
        qs=pre['questions'];shots=[score(v,F,g) for t,v in probe]
        assert all(set(x)=={F,*qs} for x in shots)
        ct['histories']+=1;ct['histories_with_new_options']+=bool(opts);ct['question_sets']+=len(qs);ct['actual_repeated_question_receipts']+=len(qs)*4
        if phase=='train':
            assert seq.index('target')>max(j for j,v in enumerate(seq) if v=='probe')
            labs=at('target');assert [t for t,_ in labs]==list(range(400,412))
            obs=[score(v,F,g) for t,v in labs];ids=pre['training_nominees'];assert all(set(o)==set(ids) for o in obs)
            vals=np.array([[o[n][1] for o in obs] for n in ids]);cts=np.stack([np.bincount(y+2,minlength=5) for y in vals]);p0=np.array([[o[n][2] for o in obs] for n in ids]).mean(1)
            for q in qs:
                assert z['root'][i]==key[0] and z['q'][i]==q and z['loc'][i].tolist()==key[2:]
                assert z['sym'][i].tolist()==[o[q][0] for o in shots]
                assert np.array_equal(z['cnt'][i,:len(ids)],cts) and np.allclose(z['fee'][i,:len(ids)],p0,atol=.016);i+=1
            ct['verified_training_targets']+=len(ids)*12
        else:
            assert seq.index('nominated453')>max(j for j,v in enumerate(seq) if v=='probe')
            assert seq.index('nominated453')<seq.index('confirm')<seq.index('sealed453')<seq.index('future')
            conf=at('confirm');future=at('future');assert [t for t,_ in conf]==list(range(130,134)) and [t for t,_ in future]==list(range(270,302))
            cc=[score(v,F,g) for t,v in conf];yy=[score(v,F,g) for t,v in future];signed=lambda n:np.array([o[n][1] for o in yy])
            rep=at('sealed453')[0]['replicates'];base=at('sealed453')[0]['v451'];nom=at('nominated453')[0]['new'];m=pre['main'];q=m['q'];ix=names.index
            for j,(paths,o) in enumerate(zip(rep,shots)):
                assert paths[ix('forced_plan')][:2]==[q,m['table'][o[q][0]]] and paths[ix('forced_fixed')][:2]==[q,m['fix']]
                assert paths[ix('self')][:2]==(paths[ix('forced_plan')][:2] if m['buy'] else [-1,m['a']])
                for l,(qq,n,a,b,c,delta) in enumerate(paths):
                    assert [qq,n]==nom[j][l];d=sum(v[n][1] for v in cc) if n!=F else 0
                    assert b==fee+(o[qq][2] if qq>=0 else 0) and c==b+(sum(v[n][2] for v in cc) if n!=F else 0) and c<=252
                    assert delta==d and a==(n if d>0 else F) and z['rep_y'][i,j,l]==signed(a).mean()
            assert rep==z['rep'][i].tolist() and rep[0]+[base]==z['policy'][i].tolist()
            pold=at('seal451')[0];oldnom=at('nominated453')[0]['old'];n,a,c,b,k,ds=pold[1]
            assert base==[oldnom[0],n,a,b,c,ds] and ds==sum(pold[2]) and a==(n if ds>0 else F)
            pc={t:score(v,F,g)[n] for t,which,v in at('receipt') if t>=130 and which==n}
            assert c==b+sum(pc[130+j][2] for j in range(k)) and pold[2]==[pc[130+j][1] for j in range(k)]
            for l,path0 in enumerate(rep[0]+[base]):assert np.array_equal(z['Y'][i,l],signed(path0[2]))
            assert np.array_equal(z['pair_y'][i],np.stack([signed(m['riv']),signed(m['fix'])]))
            assert np.array_equal(z['o'][i],[o[q][0] for o in shots])
            sig0=shots[0][q][0];rp=rep[0];a0=rp[ix('forced_plan')];b0=rp[ix('forced_fixed')]
            auto=rp[ix('self')]
            if auto[2]>=16:
                yy0=float(signed(auto[2]).mean());ll='own_new_'+('better' if yy0>0 else 'worse' if yy0<0 else 'tie')
                if ll not in ex:
                    tm,src0,dst=programs[auto[2]][-1]
                    ex[ll]=dict(key=key,second_question=auto[0],carried=carry,additional=[tm,src0,dst],
                       seen_in_original_failure=bool(tm<len(s['original']['sub']) and src0==s['original']['sub'][tm]),
                       seen_in_paid_first_reference=bool(tm<len(fpath) and src0==fpath[tm]),confirmation_signs=[c[auto[1]][1] for c in cc],
                       paid_steps=auto[4],future_over_carried=yy0,ordinary_final=rp[ix('ordinary')][2],ordinary_future=float(signed(rp[ix('ordinary')][2]).mean()))
            if a0[2]!=b0[2]:
                d=float(signed(a0[2]).mean()-signed(b0[2]).mean());lab='better' if d>0 else 'worse' if d<0 else 'tie'
                if lab not in ex:
                    ex[lab]=dict(key=key,asked_by_model=m['buy'],q=q,receipt_codes=[o[q][0] for o in shots],
                        preplanned_nominees=[m['table'][o[q][0]] for o in shots],fixed_nominee=m['fix'],new_programs={str(j):programs[j] for j in {a0[1],b0[1]}},r0_cond=a0,r0_fixed=b0,
                        conditional_future=float(signed(a0[2]).mean()),fixed_future=float(signed(b0[2]).mean()))
            if 'weights' in m:
                w=np.array(m['weights']);like=np.array(m['q_likelihood']);v=w*like[:,sig0];v/=v.sum()
                assert np.allclose(w@like,m['prob'],atol=2e-7) and np.allclose(v@like,m['next_prob'][sig0],atol=2e-7)
                d=np.array(m['rival_mode_mean'])-np.array(m['fixed_mode_mean'])
                assert np.isclose(w@d,m['prior'],atol=2e-7) and np.isclose(v@d,m['cond'][sig0],atol=2e-7)
                updates.append([key[0],.5*abs(w-v).sum(),abs((v-w)@d)])
            ct['checked_field_routes']+=4*len(rep[0])+1;ct['checked_primary_applications']+=32*len(rep[0]+[base])
            i+=1
    assert i==len(z.get('root',[]));return ct,roots,ex,updates
def main(out):
    setup=rd(out/'contract.json');ct={};roots={};ans={};allup=[]
    src=out/'source_snapshot' if (out/'source_snapshot').is_dir() else out.parent
    for name,d in setup['source'].items():assert digest(src/name)==d
    for name,d in setup['native_parent'].items():assert digest(Path(name))==d
    with ProcessPoolExecutor(5) as pool:
        for phase in ('train','field'):
            cc=Counter();rs=set();args=[]
            for folder in sorted(out.glob(phase+'_???')):
                for n in rd(folder/'manifest.json')['shards']:args.append((folder,n,phase,setup['arms']))
            for c,r,e,u in pool.map(shard,args):
                cc.update(c);rs|=r;allup.extend(u)
                for k,v in e.items():ans.setdefault(k,v)
            ct[phase]=dict(cc);roots[phase]=rs
    assert not roots['train']&roots['field']
    info={}
    if allup:
        a=np.asarray(allup);u,j,c=np.unique(a[:,0],return_inverse=True,return_counts=True);w=1/c[j];w=w/w.sum()
        info=dict(n=len(a),posterior_TV_root_mean=float(w@a[:,1]),mean_abs_change_rival_forecast=float(w@a[:,2]))
    r=dict(counts=ct,roots={k:len(v) for k,v in roots.items()},overlap=0,examples=ans,belief=info)
    with (out/'receipt_readback.json').open('x',encoding='utf8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
    print(ct,info)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
