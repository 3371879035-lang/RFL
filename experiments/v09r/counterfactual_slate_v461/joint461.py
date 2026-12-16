"""Post-reading accounting: is the adopted second/third program outside direct top3, and did it help?"""
from base461 import *
from report460 import loadfield
def run(field,rep,strict=False):
    z=loadfield(field);I=np.arange(len(z['roots']));ans=[];winners={};allids=z['slate_ids'];cp=z['actions']
    for m in (0,2,4):
        b=cp[:,m,1,1,0];a=cp[:,m,1,0,0];top=cp[:,m,0,0,0];this=z['future'][:,m,1];that=z['future'][:,m,0];C=z['cert'][:,m,1]
        val=this[I,a[:,6]].sum(1);ds=val-this[I,b[:,6]].sum(1);dt=val-that[I,top[:,6]].sum(1)
        sel=allids[I,m,1,np.maximum(a[:,6]-1,0)];new=(a[:,6]>0)&~(allids[:,m,0]==sel[:,None]).any(1);asked=a[:,0]>0;w=asked&(C[:,6]>0)
        obs=cp[:,m,1,2,0,1];pval=z['forecast'][I,m,1,:,obs];tie=pval[:,2]>np.maximum(pval[:,1],pval[:,3])
        if strict:w=w&(b[:,4]==1)&(C[:,3]>=2)
        filters={'declared_new_gain_both':w&new&(ds>0)&(dt>0),'declared_new_harm_both':w&new&(ds<0)&(dt<0),
                 'tie_more_likely_but_switch':w&tie,'new_adopted':new,'any_new_gain_both':new&(ds>0)&(dt>0),'any_new_harm_both':new&(ds<0)&(dt<0)}
        ans.append({k:int(np.sum(x)) for k,x in filters.items()}|{'declared_actual':int(w.sum()),'tie_trigger_help':int((w&tie&(ds>0)).sum()),'tie_trigger_harm':int((w&tie&(ds<0)).sum())})
        for k in ('declared_new_gain_both','declared_new_harm_both'):
            ix=np.flatnonzero(filters[k])
            if not len(ix):continue
            i=int(ix[0])
            if k not in winners or (i,m)<winners[k]:winners[k]=(i,m)
    witnesses={}
    for k,(i,m) in winners.items():
        win=int(z['window'][i]);shard=int(z['shard'][i]);root=int(z['roots'][i,0]);sw=int(z['switch'][i])
        ar=cp[i,m,1,0,0];sea=cp[i,m,1,1,0];old=cp[i,m,0,0,0];q=int(ar[0]);rival=int(z['cert'][i,m,1,3]);tok=int(ar[1]);fee=int(ar[2]);raw=field/f'w_{win:03}'/f'raw_{shard}.jsonl.gz';active=False;sl={};card=None
        with gzip.open(raw,'rt',encoding='utf8') as f:
            for line in f:
                tag,x=json.loads(line)
                if tag=='public_case':active=(x[0][0]==root and x[1]==sw)
                if active and tag=='statement_before_any_real_query' and x[0]==m:
                    sl[x[1]]=x[2]
                    if x[1]==1:card=x[9][str(q)]
        block=next(c for c in card['blocks'] if c[0]<=fee<=c[1]);assert block[3][tok]==ar[4] and block[2]==sea[4]
        routes=[(1,ar),(1,sea),(0,old)];expected=np.array(card['hz'][str(rival)])
        witnesses[k]=dict(root=root,regime=sw,seed=SEEDS[m//2],slates=sl,q=q,rival=rival,token=tok,fee=fee,conditional_probability_lead_tie_rival=expected[:,tok],
             nominated_read_sealed_top3=[int(r[4]) for _,r in routes],retained_read_sealed_top3=[int(r[6]) for _,r in routes],trial_fees=[int(r[2]) for _,r in routes],
             done_checks=[z['signed_checks'][i,m,s,a,0] if r[5] else [] for (s,r),a in zip(routes,[0,1,0])],
             future_effect_sum=[int(z['future'][i,m,s,r[6]].sum()) for s,r in routes],future_goal_failures=[int(z['fail'][i,m,s,r[6]].sum()) for s,r in routes],
             prospective_receipts_that_send_this_rival=[t for t in range(NZ) if block[3][t]==rival and block[2]!=rival and card['support'][str(rival)][t]],
             fee_block=block[:3],raw_file=str(raw.relative_to(field)))
    p.wr(rep/('joint_strict_lead.json' if strict else 'joint_changes.json'),dict(per_seed=ans,witnesses=witnesses))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),'--strict' in sys.argv)
