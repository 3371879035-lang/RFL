"""Rescore from committed decisions and raw bitfields, independently of planner/report."""
import json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
D=Path(__file__).resolve().parent
def get(n):return json.loads((D/n).read_bytes())
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
def hashobj(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def check(split):
    seal=get(split+'_seal.json');c=get(split+'_commit.json');g=get(split+'_grade.json')
    assert seal==g['seal'] and seal['commit']==sha(split+'_commit.json') and seal['lock']==sha('lock.json')==c['lock'] and seal['events']==sha(split+'_events.jsonl')
    prev='';events=[]
    for i,l in enumerate((D/(split+'_events.jsonl')).read_text(encoding='utf8').splitlines()):
        v=json.loads(l);assert v[:2]==[i,prev];prev=hashobj(v);events.append(v[2:])
    assert c['journal_end']==prev
    if split!='stream':
        assert [v[0] for v in events]==['plans','orders','received','orders','received']*2
    out=[];allrows={(r['root'],r['e']):r for r in c['rows']}
    assert len(c['rows'])==len(allrows)==len(g['rows'])
    for r,tape in zip(c['rows'],g['rows']):
        assert (r['root'],r['e'])==(tape['root'],tape['e']) and len(tape['bits'])==32
        U=np.mean([[int(v).bit_count()/2 for v in tape0] for tape0 in tape['bits']],0)
        o=r['arms'];wins=np.argsort(-U,kind='stable');top=int(wins[0]) if U[wins[0]]-U[wins[1]]>1/16 else None
        if split!='stream':
            en=o['read']['entry'];assert r['hashes']==[hashobj(o[a]['entry']) for a in ('read','sealed','shuffled')] and len(set(r['hashes']))==1
            assert o['sealed']['dec']==en['plan']['pre'] and not o['sealed']['reads'] and not o['sealed']['wd']
            if r['e']!='1':
                initial=allrows[r['root'],'1'];assert r['memory_in']==initial['arms']['read']['memory']
                assert r['admission']['frame']==initial['admission']['frame'] and o['clear']['entry']['claim'] is None
            for i,row in enumerate(r['rounds']):
                if row['q'] is None:continue
                dr,de=row['donor'];donor=allrows[dr,de]['rounds'][i];assert donor['q']==row['q'] and donor['raw'] is not None
                for j,a in enumerate(('read','shuffled')):
                    if row['orders'][j] is not None:
                        assert o[a]['reads'][i]['q']==row['q'] and o[a]['reads'][i]['s']==(row if a=='read' else donor)['raw']['symbol']
            for a in ('read','sealed','shuffled'):
                assert o[a]['paid']==sum(q['q'] is not None for q in r['rounds'])
        else:
            assert o['ordinary']['paid']==len(o['ordinary']['practice'])==o['read']['paid']==len(o['read']['reads']) and o['fixed']['paid']==0
            for row in o['ordinary']['practice']:assert len(set(row['pair']))==2 and sum(row['steps'])<=28
        ao={}
        for a,x in o.items():
            if 'reads' in x:
                en=x['entry'];wd=False
                for i,h in enumerate(x['reads']):
                    assert h['q']==en['plan']['questions'][i] and (en['plan']['ask'] if not i else en['plan']['follow'][x['reads'][0]['s']])
                    wd=wd or bool(en['active'] and h['p']<.5)
                    assert wd==h['wd'] and (not wd or h['decision']!=en['claim'][0])
                assert wd==x['wd'] and (not wd or x['dec']!=en['claim'][0])
            util=float(U[x['dec']]);ao[a]=dict(raw=util,net=util-.012*x['paid'],paid=x['paid'],dec=x['dec'],selected=int(top==x['dec']),near=int(U.max()-util<=1/16))
        out.append(dict(root=r['root'],e=r['e'],top=top,U=U.tolist(),arms=ao))
    return c,out
def mech(split):
    c,out=check(split);lookup={(r['root'],r['e']):r for r in c['rows']};klookup={(r['root'],r['e']):r for r in out}
    roots=sorted({r['root'] for r in out});xs=[];hits=Counter();gain=[];strata=defaultdict(list);don=Counter();sg=Counter();activation=Counter()
    for r in roots:
        old=lookup[r,'1']['arms']['read']['memory']['claim'];arr=[]
        for e in ('1','A','B'):
            row=lookup[r,e];z=klookup[r,e];a=row['arms'];plan=a['read']['entry']['plan'];raw=row['rounds'][0]['raw']
            pred=plan['forecast'][raw['symbol']] if raw else plan['pre']
            h=[int(pred!=plan['pre'] and pred==a[n]['dec']) for n in ('read','shuffled')]
            for n,v in zip(('read','shuffled'),h):hits[n]+=v
            hits['issued']+=int(raw is not None);hits['nonzero']+=int(pred!=plan['pre']);arr.append(h[0]-h[1])
            for i,b in enumerate(row['rounds']):
                if b['q'] is not None:
                    dr,de=b['donor'];don['total']+=1;don['self']+=int((dr,de)==(r,e));don['same_root']+=int(dr==r)
                    sg[(e=='1',i,b['q'],r,e)]+=1;sg[(e=='1',i,b['q'],dr,de)]-=1
        ss=klookup[r,'A']['arms'];d2=[ss['read']['selected']-ss[n]['selected'] for n in ('sealed','clear')]
        wa,wb=[int(lookup[r,e]['arms']['read']['wd']) for e in ('A','B')]
        bg=None
        if wb:bg=klookup[r,'B']['arms']['read']['raw']-klookup[r,'B']['U'][old[0]];gain.append(bg)
        typ='none' if old is None else ('original' if old[0]==0 else 'nonoriginal')
        strata[typ].append([wa,wb,bg]);xs.append([sum(arr)/3,*d2,wb-wa])
        for e in ('A','B'):
            s=lookup[r,e]['arms']['read'];activation[typ+'_'+e+'_active']+=int(s['entry']['active']);activation[typ+'_'+e+'_asked']+=int(bool(s['reads']))
    assert not any(sg.values())
    x=np.array(xs);v=x.mean(0);n=len(roots)
    sub={}
    for typ,vals in strata.items():
        a,b=np.array([t[:2] for t in vals]).sum(0);g=[t[2] for t in vals if t[2] is not None]
        sub[typ]=dict(n=len(vals),A=int(a),B=int(b),diff=float((b-a)/len(vals)),gain=float(np.mean(g)) if g else None)
    okdir=all(k in sub and sub[k]['n']>=4 and sub[k]['diff']>0 and (sub[k]['gain'] or 0)>0 for k in ('original','nonoriginal'))
    ds=[v[0],min(v[1:3]),v[3]];pass0=[ds[0]>=.1,ds[1]>=.1,ds[2]>=.1 and bool(gain) and np.mean(gain)>0 and okdir]
    ii=np.random.default_rng(463).integers(n,size=(10000,n));boot=x[ii].mean(1);ci=np.quantile(np.c_[boot[:,0],np.min(boot[:,1:3],1),boot[:,3]],[.025,.975],axis=0).T
    return dict(N=n,direction=dict(hits),shuffle=dict(don),primary=list(ds),second_two=list(v[1:3]),pass_gates=[bool(z) for z in pass0],
                bootstrap95=ci.tolist(),A_selected={a:sum(klookup[r,'A']['arms'][a]['selected'] for r in roots) for a in ('read','sealed','clear')},
                A_unique=sum(klookup[r,'A']['top'] is not None for r in roots),withdrawals={e:sum(lookup[r,e]['arms']['read']['wd'] for r in roots) for e in ('A','B')},
                B_gain=float(np.mean(gain)) if gain else None,B_gain_all=sum(gain)/n,strata=sub,activation=dict(activation),rows=out)
def stream():
    c,out=check('stream');roots=sorted({r['root'] for r in out});names=list(out[0]['arms'])
    def summary(rows):
        return {n:{k:float(np.mean([r['arms'][n][k] for r in rows])) for k in ('raw','net','paid')} for n in names}
    per=[summary([r for r in out if r['root']==root]) for root in roots]
    x=np.array([[rr['read']['net']-rr[n]['net'] for n in ('ordinary','fixed')] for rr in per])
    rng=np.random.default_rng(463);ii=np.c_[rng.integers(0,12,(10000,12)),rng.integers(12,24,(10000,12))];lower=np.quantile(x[ii].mean(1),.025,axis=0)
    return dict(N=len(roots),length=7,summary=summary(out),in_rate=summary(out[:84]),out_rate=summary(out[84:]),net_contrasts=x.mean(0).tolist(),
                simultaneous_lower=lower.tolist(),pass_both=bool(np.all(lower>0) and np.all(x.mean(0)>0)),per_stream=per,rows=out)
def compute():return dict(wire=mech('wire'),causal=mech('causal'),stream=stream())
if __name__=='__main__':
    z=compute();print('causal',z['causal']['primary'],z['causal']['pass_gates'],'stream',z['stream']['net_contrasts'],z['stream']['simultaneous_lower'])
    if (D/'RESULTS.json').is_file():assert get('RESULTS.json')['audit']==z;print('RESULTS.json exactly reproduced')

