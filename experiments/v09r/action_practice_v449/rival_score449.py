from rival449 import *
from analyze449 import Roots
def audit(sh):
    o=DST;i=sh['i'];raw=o/('raw_%d.jsonl.gz'%i);z=o/('data_%d.npz'%i);assert dig(raw)==sh['raw'] and dig(z)==sh['data']
    with np.load(z) as f:native={k:f[k] for k in f}
    idx=-1;active=False;cases=set()
    with gzip.open(raw,'rb') as f:
        tags=tuple(('["'+s+'",').encode() for s in ('s449','proposal449','pre449','receipt449','paid449','nomR449','readR449','sealR449','futureR449','endR449'))
        for line in f:
            if not line.startswith(tags):continue
            k,x=json.loads(line)
            if k=='s449':src=x;cases.add(src['root'])
            elif k=='proposal449':
                if active:assert apps==32
                active=False;b,F,q,nom0=x;pre=[];rec={};noms=[];cost=np.zeros(4,int);gs=[[] for _ in range(4)];fins=[];apps=0
            elif k=='pre449':
                arm,a,c=x
                if not pre:
                    active=True;idx+=1;assert native['rt'][idx]==src['root'] and native['b'][idx]==b and q==a and native['F'][idx]==F
                assert RIV[len(pre)]==arm and not rec and a==native['q'][idx,len(pre)];pre.append(c)
                if arm=='direct_rival':assert set(pre[0]['recommend'])=={a,F}
            elif k=='receipt449':
                t,a,p=x;assert len(pre)==4 and (t,a) not in rec;ref,rr=unpack(p);assert set(rr)=={F,a};rec[t,a]=dy(ref,rr,src['g'],F,a),price(ref,rr,F,a)
            elif k=='paid449':
                j,a,d,s,c=x;assert (d,c)==rec[100,a] and s%5==d+2 and pre[j]['nom_by_real_price'][s][c]==native['nom'][idx,j];cost[j]+=c
            elif k=='nomR449':
                j,n=x;assert j==len(noms) and n==native['nom'][idx,j];noms.append(n)
            elif k=='readR449':
                j,t,n,d,c=x;assert len(noms)==4 and t==130+len(gs[j]) and rec[t,n]==(d,c) and n==noms[j];cost[j]+=c;gs[j].append(d)
            elif k=='sealR449':
                j,n,a,du,c=x;assert j==len(fins) and n==noms[j] and c==cost[j] and gs[j]==du and a==(n if sum(du)>0 else F) and a==native['fin'][idx,j] and c==native['cost'][idx,j];fins.append(a)
            elif k=='futureR449':
                t,p=x;assert len(fins)==4 and t==270+apps;ref,rr=unpack(p);y={a:dy(ref,rr,src['g'],F,a) for a in rr}
                for field,ac in [('Y',fins),('candidate',noms),('tested',native['q'][idx,:3])]:np.testing.assert_array_equal(native[field][idx,apps],[y[int(a)] for a in ac])
                apps+=1
            elif k=='endR449':
                if active:assert apps==32
                active=False
    assert idx+1==sh['n'];return cases,native
def original():
    cnt=Counter()
    for p in (ROOT/'field').glob('raw_*.jsonl.gz'):
        with gzip.open(p,'rb') as f:
            for line in f:
                if line.startswith(b'["case449",'):s=json.loads(line)[1]
                elif line.startswith(b'["admit449",'):
                    b,v,_=json.loads(line)[1];F=catalogue(s)[0][v['F']]
                elif line.startswith(b'["sign449",["self",'):
                    _,t,q,c=json.loads(line)[1];a,b=c['recommend'];cnt['n']+=1;cnt['F_one_of_rivals']+=int(F in (a,b));cnt['direct_pair']+=int({F,q}=={a,b})
    return cnt
def main():
    st=rd(DST/'start.json');dn=rd(DST/'done.json');assert all(dig(ROOT/k)==v for k,v in st['files'].items())
    with ProcessPoolExecutor(6) as ex:chunks=list(ex.map(audit,dn['shards']))
    roots=set.union(*(a for a,_ in chunks));d={k:np.concatenate([x[k] for _,x in chunks]) for k in chunks[0][1]};seen=set()
    for ph in ('discovery','active','field'):seen.update(read(ph,('rt',))['rt'])
    assert not roots&seen
    S0=Roots(d['rt']);f=d['Y'].mean(1);cs=d['cost'];area=1000*f*(1-cs/BUD);m=d['q'][:,0]!=d['q'][:,1];groups={};co={}
    for grou,g in [('all_eligible',np.ones(len(m),bool)),('actually_different_tests',m)]:
        groups[grou]={}
        for j,arm in enumerate(RIV):
            de=d['delta'][:,j];groups[grou][arm]=dict(views=int(g.sum()),roots=len(set(d['rt'][g])),paid_signs_positive_tie_negative=None if j==3 else [int((g&h).sum()) for h in (de>0,de==0,de<0)],changed_immediate_nominee=int(d['changed'][g,j].sum()),retained=int((d['fin'][g,j]!=d['F'][g]).sum()),area252_x1000=S0.ci(area[:,j],g),future_x1000=S0.ci(1000*f[:,j],g),cost=S0.ci(cs[:,j],g))
        a,b=1,0;dnom=d['nom'][:,a]!=d['nom'][:,b];df=d['fin'][:,a]!=d['fin'][:,b];co[grou]=dict(direct_minus_diagnostic_area=S0.ci(area[:,a]-area[:,b],g),future=S0.ci(1000*(f[:,a]-f[:,b]),g),fee=S0.ci(cs[:,a]-cs[:,b],g),immediate_changed_difference=S0.ci(d['changed'][:,a]-d['changed'][:,b],g),nominations_differ=int((g&dnom).sum()),retained_differ=int((g&df).sum()),later_better_equal_worse=[int((g&df&z).sum()) for z in (f[:,a]>f[:,b],f[:,a]==f[:,b],f[:,a]<f[:,b])])
    o=dict(utc=time.time(),minutes=(dn['utc']-st['utc'])/60,counts=sum((Counter(sh['counts']) for sh in dn['shards']),Counter()),fresh_used_roots=len(S0.roots),V449_overlap=0,first_field_inspiration=original(),fresh_groups=groups,fresh_contrasts=co,scope='Post-V449 fresh physical one-purchase test; all four methods sign before purchase, all nominations before normal whole confirmation, futures after all seals. Only compares contexts where anchor was a contender.');wr(ROOT/'rival_result.json',o);print(enc(dict(views=len(m),different=int(m.sum()),contrast=co)))
if __name__=='__main__':main()
