"""Independent replay of the counters, paired scores, payment matching and sealed visibility."""
from world import *
from collections import defaultdict
def run(split):
    C=read(split+'_commit.json');G=read(split+'_grade.json');Z=read(split+'_results.json');S=read(split+'_seal.json')
    assert sha(split+'_commit.json')==G['commit_sha']==S['sha']==Z['commit_sha'] and sha('lock.json')==C['lock']==S['lock']
    cc={(v['root'],v['enc']):v for v in C['rows']};gg={(v['root'],v['enc']):v for v in G['rows']}
    assert len(cc)==len(gg)==3*len(roots(split))
    a=np.zeros(6);receipt_cells=defaultdict(lambda:[[],[]]);stats=Counter();gain=[]
    for (r,e),z in cc.items():
        g=gg[r,e];en=z['entry'];o=z['out'];a0=o['read'];se=o['sealed']
        assert se['posterior']==en['p'] and se['dec']==en['pre'] and not se['seen'] and not se['trace']
        assert len(set(z['pre_read_hash'][h] for h in ['read','sealed','shuffled']))==1
        if e!='1':
            assert z['public_frame']==cc[r,'1']['public_frame'] and z['memory_in']==cc[r,'1']['memory_out']
            if z['memory_in'] is not None:assert set(z['memory_in'])=={'rule','scope','log_odds'}
            assert z['clear_entry']['old'] is None
            if en['old'] is not None:assert max(en['p'])/min(en['p'])<=3+1e-9
        assert [v['t'] for v in g['tapes']]==list(range(8000,8032))
        delta=sum((v['bits'][1].bit_count()-v['bits'][0].bit_count())/2 for v in g['tapes'])/32
        for name in ['read','shuffled','clear']:
            d=o[name];old=z['clear_entry']['old'] if name=='clear' else en['old']
            wd=False
            for t in d['trace']:
                wd=wd or old is not None and t['p'][old]<.5
                assert wd==t['withdrawn']
                assert not wd or t['decision']!=old
        for i,rr0 in enumerate(z['rounds']):
            q=rr0['common']
            if q is None:continue
            assert rr0['common_reserved_steps']==28 and rr0['actual']['public']['native_steps']<=28
            dr,de=rr0['donor'];don=cc[dr,de]['rounds'][i];assert don['common']==q
            cell=receipt_cells[e=='1',i,q];cell[0].append((r,e));cell[1].append((dr,de))
            for name,u in [('read',rr0),('shuffled',don)]:
                if rr0['requested'][name]:assert o[name]['seen'][i]==u['actual']['symbol']
            if rr0['requested']['read']:stats['read_answers']+=1
        assert len(o['ordinary']['practice'])==sum(x['common'] is not None for x in z['rounds'])
        f=z['rounds'][0]['actual'];pred=en['pred'][f['symbol']] if f else 0
        for j,name in enumerate(['read','shuffled']):
            a[j]+=pred!=0 and np.sign(o[name]['dec']-en['pre'])==pred
        if e=='A':
            for j,name in enumerate(['read','sealed','clear']):
                a[2+j]+=abs(delta)>1/16 and o[name]['dec']==(2 if delta>0 else 0)
        if e in ('A','B'):
            a[5]+=(1 if e=='B' else -1)*int(a0['withdrawn'])
            if e=='B' and a0['withdrawn']:gain.append(delta*((a0['deploy']=='candidate')-int(en['old']==2)))
    for l,d in receipt_cells.values():assert sorted(l)==sorted(d)
    N=len(roots(split));metrics=[(a[0]-a[1])/(3*N),min(a[2]-a[3],a[2]-a[4])/N,a[5]/N]
    assert np.allclose(metrics,Z['primary'],rtol=0,atol=1e-12)
    assert (not gain and Z['b_withdraw_gain'] is None) or np.isclose(np.mean(gain),Z['b_withdraw_gain'])
    return dict(verified_roots=N,verified_encounters=len(cc),verified_future_tapes=len(gg)*32,distinct_shuffle_cells=len(receipt_cells),primary=metrics,b_gain=float(np.mean(gain)) if gain else None,counts=stats)
def calcheck():
    raw=read('calibration_check.json');sg=[];hits=div=frames=episodes=0
    for r in raw:
        dd=[]
        for e in ('1','A','B'):
            arr=r['receipts'][e];d=np.mean([(t['candidate'].bit_count()-t['original'].bit_count())/2 for t in arr])
            dd.append(int(np.sign(d)) if abs(d)>1/16 else 0)
            hits+=sum(t['hits']>=2 for t in arr);div+=sum(t['divergence'] for t in arr);frames+=sum(t['common_frames'] for t in arr);episodes+=len(arr)
        sg.append(dd)
    sg=np.array(sg);sa=sg[:,0]*sg[:,1]==1;sb=sg[:,0]*sg[:,2]==-1
    return dict(roots=len(raw),strict_keep_A=int(sa.sum()),strict_reverse_B=int(sb.sum()),both=int((sa&sb).sum()),signs=sg,episodes=episodes,repeat_episodes=hits,divergences=div,common_frames=frames)
if __name__=='__main__':
    split=sys.argv[1]
    if split=='calibration':x=calcheck()
    else:x=run(split)
    dump(split+'_audit.json',x);print(x)

