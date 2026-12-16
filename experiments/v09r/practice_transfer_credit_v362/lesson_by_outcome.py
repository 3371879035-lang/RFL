"""Explanatory readout: condition on what the old random purchase actually taught, never use for selection."""
from base362 import *
from rfl_practice_transfer_credit_v362 import V,empty_history,append_history
from collections import defaultdict

def collect():
    setup_cpu();data={k:defaultdict(Counter) for k in ('teachA','checkB')};lineage=[];example=None
    for i in C['sources']:
        with np.load(TE/f'{i}_paid.npz') as f:H={k:f[k] for k in f}
        local={}
        for k in data:
            with np.load(TE/f'{i}_{k}_credits.npz') as f:credit=f['n_changed_better_worse_net']
            s={}
            for d in (-1,0,1):
                ix=H['classes']==d;cr=credit[ix];u=dict(tickets=len(cr),added_actions_changed=int(cr[:,1].sum()),added_better=int(cr[:,2].sum()),
                    added_worse=int(cr[:,3].sum()),positive_lessons=int((cr[:,-1]>0).sum()),negative_lessons=int((cr[:,-1]<0).sum()),zero_lessons=int((cr[:,-1]==0).sum()),
                    net_per100_sum=float((100.*cr[:,-1]/cr[:,0]).sum()),zero_action_change=int((cr[:,1]==0).sum()))
                data[k][str(d)].update(u);s[str(d)]=u
            local[k]=s
            good=np.flatnonzero((H['classes']==1)&(credit[:,2]>0)&(credit[:,3]>0))
            if k=='checkB' and example is None and len(good):
                pos=int(good[0]);b=int(H['bout'][pos]);w=int(H['wave'][pos])
                previx=(H['bout']==b)&(H['wave']<w)
                hist=tuple(H[k0][previx] for k0 in ('h','base','classes'))
                Wa,_=adapt(*append_history(hist,H['h'][pos:pos+1],H['base'][pos:pos+1],H['classes'][pos:pos+1]),C['online_ridge'])
                with np.load(prev361.R/f'{i}_{b}_responses.npz') as o:W0=o['U'][w]
                with np.load(TE/f'{i}_{b}_checkB_readout.npz') as o:h,l,orig,rid,y=[o[x0] for x0 in ('h','base','orig','rid','y')]
                A=l+h@(W0@V)>0;B=l+h@(Wa@V)>0;impact=(B.astype(int)-A.astype(int))*y
                assert int((impact>0).sum())==int(credit[pos,2]) and int((impact<0).sum())==int(credit[pos,3])
                with np.load(RE/f'{i}_checkB.npz') as re:
                    pairs={}
                    for name,v in [('one_helped',1),('one_hurt',-1)]:
                        q=int(np.flatnonzero(impact==v)[0]);z=int(np.flatnonzero(re['root']==rid[q])[0]);bs=int(re['z0'][z]);req=int(re['z1'][z])
                        send0=bool(orig[q]^A[q]);send1=bool(orig[q]^B[q])
                        pairs[name]=dict(receiver_root=int(rid[q]),category=int(re['co'][z]),goal=int(re['goal'][z]),request=int(re['offer'][z]),initial_consensus_sends=bool(orig[q]),
                            before_lesson_sends=send0,after_lesson_sends=send1,no_request_state=bs,request_state=req,
                            before_state=req if send0 else bs,after_state=req if send1 else bs)
                example=dict(selection='First in source, bout, wave and ticket order among actual discoveries with both a helped and a hurt held receiver.',
                    source=i,bout=b,wave_zero_based=w,paid_root=int(H['root'][pos]),measured_local_flip=1,
                    n_receiver=int(credit[pos,0]),changed=int(credit[pos,1]),better=int(credit[pos,2]),worse=int(credit[pos,3]),net=int(credit[pos,4]),**pairs)
        lineage.append(local)
    for k in data:
        for dd,c in data[k].items():c['mean_single_net_per100']=c['net_per100_sum']/c['tickets']
    with (E/'lesson_by_outcome.json').open('x',encoding='utf8') as f:json.dump(dict(banks=data,by_source=lineage,example=example),f,indent=2)
    print(json.dumps(dict(held=data['checkB'],example=example),ensure_ascii=False))
if __name__=='__main__':collect()
