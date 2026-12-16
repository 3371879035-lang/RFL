"""Decode stored real interventions. Does not re-run or train the plant or network."""
from practice449 import *
def same(a,b):np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-7)
def job(task):
    ph,sh=task;i=sh['i'];o=ROOT/ph;raw=o/('raw_%d.jsonl.gz'%i);gr=o/('data_%d.npz'%i);assert dig(raw)==sh['raw'] and dig(gr)==sh['data']
    disc=ph=='discovery';live=ph=='active';arms=['self'] if live else ARMS;ks=['rt','b','X','valid','F','legacy','Y']+(['Z','D','C'] if disc else ['nom','fin','ns','ng','cost','q','gout','tq','tp','td','tc'])
    if live:ks+=['cf_d','cf_c','cf_x']
    with np.load(gr) as z:D={k:z[k] for k in ks}
    ct=Counter();parents=set();n=-1;valid=False;eg={};agent=Agent('prior' if live else 'learned') if not disc else None;zlabels={'self':agent.bank} if not disc else {};teacher=StopHead() if ph=='field' else None
    if ph=='field':zlabels['prior_self']=Agent('prior').bank
    wanted=tuple(('["'+a+'",').encode() for a in ('case449','end449','admit449','panel449','choose449','sign449','read449','nom449','receipt449','commit449','commitread449','seal449','held449','normal449','teach449','learned_stop449','legacy_read','legacy_question'))
    def checkend():
        assert apps==(16 if disc or live else 32)
        if disc:assert panel==8
        else:assert len(seals)==len(arms) and held==(4 if live else 2)
    with gzip.open(raw,'rb') as f:
        for line in f:
            if not line.startswith(wanted):continue
            k,x=json.loads(line)
            if k=='case449':s=x;parents.add(s['root']);ct['sources']+=1;continue
            if k=='admit449':
                if valid:checkend()
                b,v,c0=x;valid=bool(v['g']);apps=held=panel=0;receipts={};signs={};seals={};noms={};bills=Counter();qseq={a:[] for a in arms};gseq={a:[] for a in arms};last={};firstnom={};paid={};claimlast={}
                if valid:
                    n+=1;ct['views']+=1;orig,L=catalogue(s);F=orig[v['F']];assert s['root']==D['rt'][n] and b==D['b'][n] and F==D['F'][n];same(v['X'],D['X'][n]);same(orig,D['legacy'][n]);same(L,D['valid'][n])
                    if not disc:
                        H=agent.begin(np.asarray(v['X']),feat(s['r'],F,orig,L,s['g']),F,L);ww={a:H.w.copy() for a in ('self','learned_gate_same','adopted_gate_same')};lastp={}
                continue
            if k=='end449':
                if valid:checkend()
                valid=False;continue
            assert valid
            if k=='panel449' or k=='normal449':
                bb,t,pack=x;ref,rr=unpack(pack);assert bb==b and set(rr)==set(np.flatnonzero(L))
                if k=='normal449':assert len(seals)==len(arms) and held==(4 if live else 2) and t==270+apps
                if disc:assert t==(100+panel if panel<8 else 200+apps)
                for a,cr in rr.items():
                    assert len(cr['tr'])==len(cr['sub']);d=dy(ref,rr,s['g'],F,a)
                    if t<200:
                        assert d==D['D'][n,panel,a] and price(ref,rr,F,a)==D['C'][n,panel,a];np.testing.assert_array_equal(process(rr[F],cr,s['r']),D['Z'][n,panel,a])
                    else:assert d==D['Y'][n,apps,a]
                if t<200:panel+=1
                else:apps+=1
                ct['all_programs_in_panels']+=len(rr);continue
            if k=='receipt449':
                t,a,p=x;assert (t,a) not in receipts;ref,rr=unpack(p);assert set(rr)=={F,a} and L[a];receipts[t,a]=(dy(ref,rr,s['g'],F,a),process(rr[F],rr[a],s['r']),price(ref,rr,F,a));ct['actual_unique_paid_pairs']+=1
            elif k=='choose449':
                arm,i0,best,v0,uq,q,fee,expl=x;assert not apps and not held and bills[arm]==fee and arm not in noms
                if i0==0:firstnom[arm]=best
                if q is not None:assert L[q] and q!=F
                last[arm]=(100+i0,q,best)
            elif k=='sign449':
                arm,t,q,ce=x;assert last[arm][:2]==(t,q) and (arm,t) not in signs;same(sum(ce['prob']),1.);signs[arm,t]=ce
                if ce['different']:assert ce['recommend'][0]!=ce['recommend'][1]
            elif k=='read449':
                arm,t,q,d0,obs,fee,nn,wp=x;d1,proc,bill=receipts[t,q];ce=signs[arm,t];assert (d0,fee)==(d1,bill)
                from net449 import zcode
                zz=5*int(zcode(proc[None],zlabels.get(arm,zlabels['self']))[0])+d0+2
                if arm in ww:
                    ww[arm]=H.update(ww[arm],q,obs,'full');same(wp,ww[arm])
                assert zz==obs and ce['nom_by_real_price'][obs%5 if arm=='yoked_end' else obs][fee]==nn;same(sum(wp),1.)
                qseq[arm].append(q);bills[arm]+=fee;ct['before_observation_predictions_read']+=1
                if arm=='self':
                    ct['self_nom_effect_of_evidence_same_price']+=int(nn!=ce['unread_by_real_price'][fee]);ct['self_process_increment_same_price']+=int(nn!=ce['terminal_by_real_price'][obs%5][fee]);ct['self_process_increment_on_tie_same_price']+=int(d0==0 and nn!=ce['terminal_by_real_price'][obs%5][fee]);ct['self_paid_questions']+=1;ct['self_conditional_opposed']+=int(ce['different']);ct['self_purchased_end_ties']+=int(d0==0);ct['self_change_after_purchase']+=int(nn!=last[arm][2]);ct['self_tie_and_change_after_purchase']+=int(d0==0 and nn!=last[arm][2]);ct['self_submitted_command_changed']+=int(proc[1]>0 or proc[0]!=0);ct['self_public_run_divergence']+=int(proc[2]>0 or proc[0]!=0)
                    ci,cj=ce['modes'];flip=ce['different'] and ((ce['prior'][ci]>=ce['prior'][cj])!=(wp[ci]>=wp[cj]));ct['self_rival_reversals']+=int(flip)
                    qc=dict(root=s['root'],branch=b,rules=s['r'],F=F,q=q,case_goal=s['g'],terminal_difference=d0,learned_process=int(obs//5),recommendations=ce['recommend'],modes=ce['modes'],prior_odds=ce['prior'][ci]/ce['prior'][cj],posterior_odds=wp[ci]/wp[cj],forecast_of_this_observation=[ce['claimed'][u][obs] for u in (0,1)],immediate_nom_before=last[arm][2],nom_after_read=nn)
                    if flip and d0==0 and nn!=last[arm][2]:claimlast['self']=qc
            elif k=='legacy_question':lq,lc,_,ce=x
            elif k=='legacy_read':
                ss,nom,raw=x;assert w.witness(raw,s['r'],s['g'],[lq])[0,lc]==ss;bills['original448']+=w.costs(raw);qseq['original448']=[-2]
            elif k=='nom449':
                arm,a,fee,qs,pr=x;assert arm not in noms and L[a] and bills[arm]==fee;noms[arm]=a
                if live and arm=='self':teaching_prior=ww['self'].copy();teaching_fee=fee;teaching_d=[]
            elif k=='commit449':
                arm,a,t,su,rem,fee,pr,mu=x;assert noms[arm]==a and len(gseq[arm])==t-130 and sum(gseq[arm])==su and fee==bills[arm];paid[arm,t]=rem>0
            elif k=='commitread449':
                arm,t,a,d0,obs,fee=x;d1,proc,bill=receipts[t,a];assert noms[arm]==a and (d0,fee)==(d1,bill)
                if arm!='original448':assert paid[arm,t]
                if arm in ww:
                    sym=H.symbol(proc,d1);assert sym==obs;ww[arm]=H.update(ww[arm],a,sym,'full');lastp[arm]=proc
                gseq[arm].append(d0);bills[arm]+=fee
            elif k=='seal449':
                arm,a,fin,qs,gs,fee=x;j=arms.index(arm);assert noms[arm]==a and gs==gseq[arm] and fee==bills[arm] and fee<=252 and fin==(a if sum(gs)>0 else F);assert (a,fin,fee,len(qseq[arm]),len(gs))==tuple(D[z][n,j] for z in ('nom','fin','cost','ns','ng'));seals[arm]=fin;ct['final_seals']+=1
            elif k=='teach449':
                z,a,d0,fee,was=x;assert live and len(seals)==1 and not held and not apps and noms['self']==a;dz,proc,pc=receipts[130+z,a];assert (dz,pc)==(d0,fee)==(int(D['cf_d'][n,z]),int(D['cf_c'][n,z]));ct['stop_training_actual_pairs']+=1;ct['stop_training_extra_pairs']+=int(not was);teaching_prior=H.update(teaching_prior,a,H.symbol(proc,dz),'full');teaching_fee+=pc;teaching_d.append(dz)
                if z<3:same(inputs(H,teaching_prior,a,teaching_fee,z+1,teaching_d,proc),D['cf_x'][n,z])
            elif k=='learned_stop449':
                arm,j,v,choice=x;assert arm in ('learned_gate_same','adopted_gate_same') and len(gseq[arm])==j and choice==int(v>0);ct['decisions_by_learned_stopper']+=1;same(v,teacher.gain(j,inputs(H,ww[arm],noms[arm],bills[arm],j,gseq[arm],lastp[arm])))
            elif k=='held449':
                if not live:
                    choice='learned_gate_same' if teacher.lock['selection']['adopted'] else 'best_fixed_same';assert seals['adopted_gate_same']==seals[choice] and bills['adopted_gate_same']==bills[choice] and len(qseq['ordinary_same_count'])==len(qseq['self'])
                t,a,d0,fee=x;assert len(seals)==len(arms) and t==170+held and apps==0;d1,proc,bill=receipts[t,a];assert (int(D['tq'][n,held]),int(D['td'][n,held]),int(D['tc'][n,held]))==(a,d0,fee) and d1==d0 and bill==fee;np.testing.assert_array_equal(proc,D['tp'][n,held]);held+=1
            if not disc and k=='seal449' and len(seals)==len(arms) and 'self'in claimlast:
                qc=claimlast['self'];qc=dict(qc,nom=noms['self'],self_kept=seals['self'],unread_kept=seals.get('yoked_unread'),self_future_delta=float(D['Y'][n,:,seals['self']].mean()))
                for key,gc in [('first_tie_changes_plan',True),('different_from_unread','yoked_unread'in seals and seals['self']!=seals['yoked_unread'])]:
                    if gc and key not in eg:eg[key]=qc
    assert n+1==sh['n'];return parents,ct,eg
def main():
    phases=('discovery','active','field');counts={};roots=[];examples={}
    with ProcessPoolExecutor(6) as ex:
        for ph in phases:
            z=list(ex.map(job,[(ph,s) for s in rd(ROOT/ph/'done.json')['shards']]));counts[ph]=sum((v[1] for v in z),Counter());roots.append(set.union(*(v[0] for v in z)));print(ph,counts[ph]['views'],flush=True)
            if ph=='field':
                for _,_,r in z:
                    for k,v in r.items():examples.setdefault(k,v)
    assert not any(a&b for i,a in enumerate(roots) for b in roots[i+1:])
    older=set()
    for ph in ('discover','active_a','active_b','field','odds_field'):
        for f in (PREV/ph).glob('batch_*.npz'):
            with np.load(f) as z:older.update(map(int,z['rt']))
    assert not any(a&older for a in roots);times=[]
    for name in ('discovery','prior','active','learned','stop_head','field'):
        o=ROOT/name;start=rd(o/'start.json');end=rd(o/('done.json' if name in phases else 'lock.json'));assert all(dig(ROOT/s)==h for s,h in start['files'].items());times.extend((start['utc'],end['utc']))
    assert times==sorted(times);out=dict(utc=time.time(),scope='New stored native actions, observations and outcomes; no environment replay',counts=counts,source_root_counts=[len(a) for a in roots],V448_measured_roots=len(older),overlap=0,examples=examples);wr(ROOT/'audit.json',out);print(enc(counts['field']))
if __name__=='__main__':main()
