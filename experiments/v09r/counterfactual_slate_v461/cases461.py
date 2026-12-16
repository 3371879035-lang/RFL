"""Read prospective commitments back from the physical archive, not from a post-hoc fit."""
from base461 import *
from report460 import loadfield
proc=['所记经过不变','送出的请求变了','实际执行的动作变了','公开中途状态变了','替代路线更短','替代路线更长']
def say(z):return f'{proc[z//5]}；本次外部效应差 {z%5-2:+d}'
def examples(field,report):
    z=loadfield(field);rr=z['actions'];ii=np.arange(len(rr));want={}
    for m in (0,2,4):
        a=rr[:,m,1,0,0];b=rr[:,m,1,1,0];C=z['cert'][:,m,1];q=a[:,0];rival=C[:,3];g=z['future'][:,m,1];d=g[ii,a[:,6]].sum(-1)-g[ii,b[:,6]].sum(-1)
        changed=np.any(np.sort(z['slate_ids'][:,m,1])!=np.sort(z['slate_ids'][:,m,0]),axis=1);asked=q>0;paid=changed&asked
        aud=z['audited']>0;X=z['external_audit'][:,m,1];u=X[:,:,1]*(X[:,:,0]>0);k=np.sign(u[ii,rival]-u[:,1])
        strict=paid&(C[:,6]>0)&(b[:,4]==1)&(rival>=2)
        opts={'declared_lead_to_challenger_helped':strict&(d>0),'declared_lead_to_challenger_harmed':strict&(d<0),
              'declared_lead_to_challenger_not_retained':strict&(a[:,6]==b[:,6]),
              'any_declared_reversal_helped':paid&(C[:,6]>0)&(d>0),'any_declared_reversal_harmed':paid&(C[:,6]>0)&(d<0),
              'different_action_harmed':paid&(d<0),'expected_branch_not_seen':paid&(C[:,4]>0)&(a[:,4]==b[:,4])&(C[:,6]==0),
              'audited_first_really_inferior_and_changed':paid&aud&(k>0)&(C[:,6]>0)&(d>0),
              'audited_real_tie_but_declared_reversal':paid&aud&(k==0)&(C[:,6]>0)}
        for key,v in opts.items():
            opts_ix=np.flatnonzero(v)
            if not len(opts_ix):continue
            i=int(opts_ix[0]);id0=(int(z['window'][i]),int(z['shard'][i]),i,m)
            if key not in want or id0<want[key]:want[key]=id0
    out={}
    for key,(win,sh,i,m) in want.items():
        root=int(z['roots'][i,0]);sw=int(z['switch'][i]);a,b=rr[i,m,1,(0,1),0];q=int(a[0]);signal=int(a[1]);fee=int(a[2])
        raw=field/f'w_{win:03}'/f'raw_{sh}.jsonl.gz';active=False;slates={};actual={};stamp={};prior2=None
        with gzip.open(raw,'rt',encoding='utf8') as f:
            for line in f:
                k,x=json.loads(line)
                if k=='public_case':active=x[0][0]==root and x[1]==sw
                if not active:continue
                if k=='statement_before_any_real_query' and x[0]==m:
                    slates[x[1]]=x[2]
                    if x[1]==1:stamp=x[9][str(q)]
                if k=='before_third' and x[0]==m:prior2={'two_programs':x[2],'planned_trial':x[3]['q'],'first_stage_rival':x[3]['rival']}
                if k=='physical_program' and x[0]=='A' and x[1]==111:
                    pg=tuple(map(tuple,x[2]));actual[pg]=x[3]
        rival=int(stamp['rival']);h=np.array(stamp['hz'][str(rival)]);block=next(bl for bl in stamp['blocks'] if bl[0]<=fee<=bl[1])
        assert block[2]==b[4] and block[3][signal]==a[4]
        pg=tuple(map(tuple,slates[1][q-1]));pre=z['prepost'][i,m,1,0];yy=z['future'][i,m,1];fl=z['fail'][i,m,1];C=z['cert'][i,m,1]
        typical=[[(s,say(s),float(row[s])) for s in map(int,np.argsort(-row)[:3])] for row in h]
        promising=sorted([t for t in range(NZ) if block[3][t]==rival and block[2]!=rival and stamp['support'][str(rival)][t] and stamp['post'][t][rival]>stamp['post'][t][block[2]]],key=lambda t:-stamp['p'][t])
        out[key]=dict(posthoc_illustration=True,root=root,regime=['保持','切换'][sw],model_initialization=SEEDS[m//2],raw=str(raw.relative_to(field)),
            shortlist_top3=slates[0],shortlist_conditional=slates[1],two_program_stage=prior2,q=q,rival=rival,estimated_probe_fee=stamp['fee_est'],actual_probe_fee=fee,
            typical_tokens_leader_tie_rival=typical,declared_reversal_tokens_for_actual_fee=[(t,say(t),stamp['p'][t]) for t in promising],
            actual_token=signal,actual_observation=say(signal),prob_of_observed_if_leader_tie_rival=h[:,signal],unconditional=stamp['p'][signal],
            actual_warranted_rival_trigger=bool(C[6]),pre_values=pre[0],post_values=pre[1],read_nom=int(a[4]),seal_nom=int(b[4]),
            four_diffs_read_seal=[z['signed_checks'][i,m,1,arm,0].tolist() if r[5] else [] for arm,r in [(0,a),(1,b)]],
            selected_read_seal=[int(a[6]),int(b[6])],uses_32_failures_read_seal_F=[int(fl[r].sum()) for r in (a[6],b[6],0)],effect_sum_read_seal=[int(yy[r].sum()) for r in (a[6],b[6])],
            actual_pair_outcome_bits=[actual[k]['bit'] for k in ((),pg)],actual_pair_request_counts=[len(actual[k]['sub']) for k in ((),pg)],
            independently_assayed=bool(z['audited'][i]),independent_measurement=(z['external_audit'][i,m,1] if z['audited'][i] else None))
    p.wr(report/'witnesses.json',out)
if __name__=='__main__':examples(*[Path(x) for x in sys.argv[1:]])
