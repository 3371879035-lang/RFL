"""Read stored trajectories and visible prefixes; reconstruct decisions, candidate witnesses, and the price of practice. No simulator/fitting."""
from pathlib import Path
import sys,json,gzip,csv,hashlib,math
from collections import Counter,defaultdict
from random import Random
import numpy as np
import torch
E=Path(__file__).resolve().parent;P=E.parent/'path_feedback_v337';ROOT=E.parents[2];R=E/'run1'
sys.path.insert(0,str(P))
from review337 import read,events,mask,input_at,prefix,rel,change,stat,net_eval,hashstate,choose
C=read(E/'contract.json');A=('uniform','directed')
def aggregate():return defaultdict(Counter)
def dump(k,o):
    with (E/k).open('x',encoding='utf8') as f:json.dump(o,f,indent=2,allow_nan=False,ensure_ascii=False);f.write('\n')
def oldrows(i):
    rows={str('336:'+str(q['r'])):dict(x=q['x'],actions=q['actions'],ys=q['ys']) for q in read(P/'run1'/'archive.json') if q['stage']==336 and q['i']==i}
    for e in events(P/'run1'/f'{i}.jsonl.gz'):
        if e['event']=='receipt':
            q=e['record'];rows['337:'+str(q['r'])]=dict(x=q['x'],actions=q['actions'],ys=q['ys'])
        if e['event']=='update' and e['k']==12:break
    assert len(rows)==144;return rows
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def life(i,st,ls,examples,which):
    former=read(P/'run1'/f'{i}.json');close=read(R/f'{i}.json')
    old=oldrows(i);history={m:dict(old) for m in A};rules={};info={};reqs={};parents={m:{'base':'old_end','rules':[]} for m in A};noms={};plans={};updated={};proofs={};ret={}
    paths={};sites={};bills=defaultdict(Counter);count=Counter();branch={};weightsums={};sq={};inout=defaultdict(Counter);pn=defaultdict(Counter);heldlocal=defaultdict(Counter)
    jobs=defaultdict(list);source_cost=[];source_rules=Counter();cycle=0;last={};base0=dict(base='old_end',rules=[])
    with np.load(P/'run1'/'scale.npz') as scales:mu,sd=scales['center'],scales['scale']
    def side(rule,x):return np.tanh((np.asarray(x)-mu)/sd)@rule['w']>=rule['cut']
    def plus(p,r):return dict(base=p['base'],rules=p['rules']+[r['id']])
    def job(plan,s,j,detail=None):
        jobs[plan['base']].append((s['x'],s['actions'],plan['rules'],j,detail))
    def resolved(m):
        if m in A:return parents[m]
        if m=='net_u':return {'base':updated.get('uniform','old_end'),'rules':[]}
        if m=='net_d':return {'base':updated.get('directed','old_end'),'rules':[]}
        if m=='old_end':return base0
        if m=='draft_d':return noms['directed'][1]
        return plans.get(m)
    for seq,e in enumerate(events(R/f'{i}.jsonl.gz')):
        assert e['seq']==seq;ev=e['event'];ph,k,m,tag,r=[e.get(j) for j in ('phase','k','arm','tag','root')];key=ph,k,m,tag,r
        if ev=='origin':
            org=e;assert list(old)==e['old_history'] and e['seed']==C['seed']+i
        elif ev=='path':
            tr=e['trace'];z=e['Z'];assert mask(tr)==z and len(tr) in range(1,15) and all(j==q['at']['t'] for j,q in enumerate(tr))
            assert key not in paths;paths[key]=(z,len(tr),digest(tr));last=(key,tr)
            count.update(episodes=1,steps=len(tr));st['physical'][ph].update(episodes=1,steps=len(tr))
            for a in e['charged']:
                bills[a].update(episodes=1,steps=len(tr));st['charges_by_phase'][a+'_'+ph].update(episodes=1,steps=len(tr))
            if ph=='practice':
                branch[r,m]=e
                if m=='shared':assert e['charged']==list(A) and tag=='K'
            if ph=='curve':stat(st['curve'][str(k)+'_'+m],z)
        elif ev=='choice':
            s=e['site'];assert last[0]==key;sites[key]=s
            if s:
                tr=last[1];t=s['t'];act=s['actions'];assert len(set(act))==3 and input_at(tr,t)==s['x'] and tr[t]['at']['action']==act[s['d']]
                if e['model']=='experiment_plan':
                    if ph=='whole':
                        par,dr=noms[m];p={'current':par,'condition':dr,'neural':dict(base=updated[m],rules=[])}[tag]
                    else:p=resolved(m) if tag!='installed' or ret[m]['role']=='draft' else None
                    assert p is not None and p['base']==s['scores']['base'];job(p,s,s['d'],s['scores'])
        elif ev=='hypotheses':
            cycle=e['cycle'];key0=(cycle,m);parents[m]=e['parent'];assert e['history']==len(history[m])
            if cycle==1:assert parents[m]==base0
            else:assert parents[m]==proofs[m]
            info[m]=e['rules'];weightsums[m]=np.zeros(len(info[m]));sq[m]=0.;st['mechanism'][m].update(cycles=1,proposed=len(info[m]),witness_pairs_searched=e['search']['witness_pairs'])
            for q in info[m]:
                rules[q['id']]=q;assert q['src']!=q['dst'];c=st['mechanism'][m];c['oblique_proposed']+=int(q['axis']==25)
                yy=[]
                for nm,expect in (('witness_for',1),('witness_against',-1)):
                    ww=history[m][q[nm]];ix=[ww['actions'].index(q[t]) for t in ('dst','src')];delta=rel(*(ww['ys'][j] for j in ix))
                    assert delta==expect and bool(side(q,ww['x']))==(expect==1);yy.append(ww)
                dist=float(np.linalg.norm(np.tanh((np.array(yy[0]['x'])-mu)/sd)-np.tanh((np.array(yy[1]['x'])-mu)/sd))/math.sqrt(len(mu)))
                assert abs(dist-q['witness_distance'])<1.e-7 and q['historical_switch']>0
                assert math.isclose(q['discovery_score'],(q['gain']-q['loss'])/math.sqrt(1+q['historical_switch']))
                source_rules[m]+=1
        elif ev=='request':
            branch={};reqs[k]=e;eligible=[t for t in e['roots'] if str(t) in e['sites']]
            rr=Random(org['seed']*733+k);rr.shuffle(eligible);n=min(8,len(eligible))
            cells=[(eligible[j::n],rr.random()) for j in range(n)]
            assert [(c,u) for c,u in e['cells']]==cells and all(q['steps_so_far']==q['t'] for q in e['sites'].values())
            assert not any(('practice',k,'shared','K',rt) in paths for rt in e['roots'])
            rb={}
            for a in A:
                preds=e['predictions'][a];wh=np.r_[0.,weightsums[a]]/math.sqrt(1+sq[a]);ww=np.exp(wh-wh.max());ww/=ww.sum();assert np.allclose(ww,e['weights'][a])
                for r0,row in e['sites'].items():
                    pp=[parents[a]]+[plus(parents[a],q) for q in info[a]]
                    assert len(pp)==len(preds[r0])
                    for p,ix in zip(pp,preds[r0]):job(p,row,ix)
                bought=[];pmap={}
                for group,u in cells:
                    ds=[]
                    for r0 in group:
                        mass=np.bincount(preds[str(r0)],weights=ww,minlength=3);ds.append(max(0.,1-mass@mass))
                    pr=np.full(len(group),1/len(group)) if a=='uniform' or sum(ds)<1.e-12 else .5/len(group)+.5*np.array(ds)/sum(ds)
                    assert np.allclose(pr,[e['probabilities'][a][str(rt)] for rt in group]);bought.append(group[min(len(group)-1,np.searchsorted(np.cumsum(pr),u,side='right'))])
                assert bought==e['bought'][a];stem=st['ask'][a];stem.update(offered=len(eligible),bought=len(bought),encountered=len(e['roots']))
                stem['disputed_offered']+=sum(len(set(v))>1 for v in preds.values())
                stem['disputed_bought']+=sum(len(set(preds[str(t)]))>1 for t in bought)
            assert len(e['bought']['uniform'])==len(e['bought']['directed'])
        elif ev=='observation':
            rq=reqs[k];row=rq['sites'][str(r)];t=row['t'];rec=branch[r,'shared'];tr=rec['trace'];assert input_at(tr,t)==row['x'] and tr[t]['at']['action']==row['actions'][0]
            owners=[a for a in A if r in rq['bought'][a]];ys=[rec['Z'],None,None];assert owners==e['buyers'] and rec['seq']>rq['seq']
            if owners:
                for j,b in enumerate(('closed','alt'),1):
                    pp=branch[r,b];assert pp['charged']==owners;prefix(rec,pp,t,row['actions'][j]);ys[j]=pp['Z']
            assert ys==e['ys']
            for a in A:
                w=ys if a in owners else [ys[0],None,None]
                history[a]['p:'+str(r)]=dict(x=row['x'],actions=row['actions'],ys=w)
                if a not in owners:continue
                d=rq['predictions'][a][str(r)];pr=rq['probabilities'][a][str(r)];sq[a]+=(1/pr)**2
                pred_id=[0,*range(1,len(d))]
                c=st['paid_outcomes'][a];c.update(triples=1,older_hurts=int(rel(ys[1],ys[0])<0),some_actual_difference=int(len(set(ys))>1))
                for yy in ys[1:]:change(st['cost_of_trying'][a],ys[0],yy)
                for j,q in enumerate(info[a]):
                    ruleid=q['id'];swt=d[j+1]!=d[0];dd=rel(ys[d[j+1]],ys[d[0]])
                    weightsums[a][j]+=dd/pr
                    if swt:change(pn[ruleid],ys[d[0]],ys[d[j+1]])
                    if q['src'] in row['actions'] and q['dst'] in row['actions']:
                        eff=rel(ys[row['actions'].index(q['dst'])],ys[row['actions'].index(q['src'])]);s0='in' if side(q,row['x']) else 'out'
                        inout[ruleid][s0+'_n']+=1;inout[ruleid][s0+'_sum']+=eff;inout[ruleid][s0+('_plus' if eff>0 else '_minus' if eff<0 else '_neutral')]+=1
        elif ev=='nominate':
            assert np.allclose(e['weighted_gain'],weightsums[m]) and np.isclose(e['weight2'],sq[m])
            ix=e['lead'];assert ix==(int(np.argmax(weightsums[m])) if len(info[m]) else None)
            dr=plus(parents[m],info[m][ix]) if ix is not None else parents[m];assert dr==e['draft']
            updated[m]=e['net'];noms[m]=(parents[m],dr)
            ss=torch.load(R/f"{i}_{e['net']}.pt",weights_only=True,map_location='cpu');assert hashstate(ss)==e['weight_hash'] and e['fit']['steps']==72
            c=st['mechanism'][m];c['nominated_second']+=int(ix==1);c['nominated_nonpositive']+=int(ix is not None and weightsums[m][ix]<=0)
            for j,q in enumerate(info[m]):
                h=q['id'];v=inout[h];tested=v['in_n']>0 and v['out_n']>0
                supported=v['in_plus']>0 and v['out_minus']>0;contrary=v['in_minus']>0 or v['out_plus']>0
                c.update(both_sides_observed=int(tested),both_directions_seen=int(supported),some_contrary=int(contrary),positive_online=int(weightsums[m][j]>0),negative_online=int(weightsums[m][j]<0),zero_online=int(weightsums[m][j]==0))
                if tested:c['inside_minus_outside_positive']+=int(v['in_sum']/v['in_n']>v['out_sum']/v['out_n'])
                st['side_counts'][m].update(v);st['prospective_switch'][m].update(pn[h])
        elif ev=='inherit':
            ep=e['cycle'];roles=('current','condition','neural');gains=dict.fromkeys(roles,0);added=0;ctr=defaultdict(Counter);test_examples={}
            for r0 in org['banks']['whole'][(ep-1)*48:ep*48]:
                keyseq=[('whole',ep,m,b,r0) for b in roles];zz=[paths[key][0] for key in keyseq];st0=[sites[key] for key in keyseq];ss=st0[0]
                for j,pn0 in enumerate(roles[1:],1):
                    d=rel(zz[j],zz[0]);gains[pn0]+=d;change(ctr[pn0],zz[0],zz[j])
                    if d and j==1:test_examples.setdefault('gain' if d>0 else 'loss',dict(root=r0,before=zz[0],after=zz[j],old_action=st0[0]['actions'][st0[0]['d']],new_action=st0[j]['actions'][st0[j]['d']]))
                if ss is None:assert all(s is None for s in st0);continue
                observed=[None]*3
                for j,s in enumerate(st0):
                    assert s['t']==ss['t'] and s['x']==ss['x'] and s['actions']==ss['actions'];idx=s['d'];assert observed[idx] in (None,zz[j]);observed[idx]=zz[j]
                added+=1;history[m]['w:'+str(r0)]=dict(x=ss['x'],actions=ss['actions'],ys=observed)
            assert added==e['added'] and gains==e['gains'];whichwon=max(('current','neural','condition'),key=lambda b:gains[b])
            assert whichwon==e['winner'];par,dr=noms[m];kept={'current':par,'condition':dr,'neural':dict(base=updated[m],rules=[])}[whichwon]
            assert e['kept']==kept;parents[m]=proofs[m]=kept
            st['inherit'][m][whichwon]+=1
            for r0,c in ctr.items():st['whole_'+r0][m].update(c)
            st['whole_selected'][m].update(ctr[whichwon] if whichwon!='current' else Counter(n=48,same=48))
            st['per_cycle_inherit'][str(ep)+'_'+m][whichwon]+=1
            if ep==2 and m=='directed':plans.update(d96=kept,net96=dict(base=updated[m],rules=[]))
            if dr['rules']:
                q=rules[dr['rules'][-1]]
                which.append(dict(i=i,cycle=ep,arm=m,nominated=q['id'],src=q['src'],dst=q['dst'],axis=q['axis'],cut=q['cut'],witness=[q['witness_for'],q['witness_against']],fresh_sides=inout[q['id']],survey_gain=float(max(weightsums[m])),whole_gain=gains['condition'],neural_gain=gains['neural'],winner=whichwon))
                if test_examples:examples.setdefault(m+'_'+whichwon,dict(source=i,cycle=ep,rule=q,examples=test_examples,fresh_sides=inout[q['id']],whole_gains=gains))
        elif ev=='checkpoint':
            assert all(e['bill'][a]==bills[a] for a in (*A,'online'));assert len(set(bills[a]['episodes'] for a in (*A,'online')))==1
            for a in (*A,'online'):st['checkpoint_cost'][str(e['cycle'])+'_'+a].update(bills[a])
        elif ev=='retain':ret[m]=e['verdict']
        elif ev=='end':
            assert count==e['counts']==close['counts'] and all(bills[a]==e['bill'][a] for a in bills)
            for nm,p in close['final_plans'].items():assert resolved(nm)==p
    # Independently recompute base neural margins from immutable weights and conditional execution from visible prefixes.
    for b,list0 in jobs.items():
        st0=torch.load(P/'run1'/f'{i}_end.pt' if b=='old_end' else R/f'{i}_{b}.pt',weights_only=True,map_location='cpu')
        distinct={};scores={}
        for x,a,ids,j,detail in list0:distinct[tuple(x),tuple(a)]=dict(x=x,actions=a)
        ks=list(distinct)
        for off in range(0,len(ks),128):
            keys=ks[off:off+128];sc=net_eval(st0,[distinct[key] for key in keys])[0];scores.update(zip(keys,sc))
        for x,a,ids,j,de in list0:
            v=scores[tuple(x),tuple(a)];n0=choose(v);idx=n0;fired=[]
            for rid in ids:
                ru=rules[rid]
                if a[idx]==ru['src'] and ru['dst'] in a and side(ru,x):idx=a.index(ru['dst']);fired.append(rid)
            assert idx==j
            if de:assert de['neural_pick']==n0 and de['fired']==fired and np.allclose(de['neural_margins'],v,atol=2.e-5)
        st['verification']['all'].update(neural_contexts=len(ks),preaction_decisions=len(list0))
    def get(r,m,ph='held',tag='policy'):return paths[ph,None,m,tag,r]
    for m in C['retain']:
        oo=[get(r,'anchor','panel')[0] for r in org['banks']['panel']];nn=[get(r,m,'panel')[0] for r in org['banks']['panel']]
        role='draft' if oo!=nn and all(not a&~b for a,b in zip(oo,nn)) else 'current'
        assert ret[m]['profiles']==dict(current=oo,draft=nn) and ret[m]['role']==role==close['kept'][m];st['final_gate'][m][role]+=1
    cmps=[('uniform','directed'),('net_d','directed'),('net_u','uniform'),('net_u','net_d'),('old_end','directed'),('old_end','net_d'),('base','directed'),('anchor','directed'),('online','directed'),('d96','directed'),('net96','net_d'),('veto','directed'),('old_end','uniform'),('draft_d','directed')]
    fr=org['banks']['held'];n_elig=0;ruled=defaultdict(Counter)
    for r in fr:
        zz={m:get(r,m)[0] for m in C['held']}
        for m,z in zz.items():stat(st['raw'][m],z);stat(heldlocal[m],z)
        for a,b in cmps:change(st['paired'][a+'->'+b],zz[a],zz[b])
        for m in C['retain']:
            q=get(r,m,tag='installed');src=m if close['kept'][m]=='draft' else 'anchor';assert q==get(r,src);stat(st['installed'][m],q[0])
        ff=[get(r,m) for m in ('veto','closed','alt')];s=sites['held',None,'veto','policy',r];synth=('uniform','directed','net_d','net_u','d96','net96','draft_d','old_end')
        if not s:
            assert all(get(r,m)==ff[0] for m in synth);continue
        n_elig+=1
        for m in synth:
            dec=sites['held',None,m,'policy',r];assert dec['x']==s['x'] and dec['t']==s['t'] and dec['actions']==s['actions'] and get(r,m)==ff[dec['d']]
            h=dec['scores'];b=h['neural_pick'];j=dec['d'];c=st['rule_use'][m];c.update(eligible=1,any_condition_fired=int(bool(h['fired'])),changed_final_action=int(b!=j))
            if b!=j:
                change(ruled[m],ff[b][0],ff[j][0]);change(st['rule_only'][m],ff[b][0],ff[j][0]);d=rel(ff[j][0],ff[b][0])
                if d:examples.setdefault(m+'_held_'+('gain' if d>0 else 'loss'),dict(source=i,root=r,t=s['t'],action_before=dec['actions'][b],action_after=dec['actions'][j],goal_before=ff[b][0],goal_after=ff[j][0],rule=rules[h['fired'][-1]]))
        for a,b in cmps:
            if a in synth and b in synth:
                s1,s2=[sites['held',None,m,'policy',r] for m in (a,b)]
                if s1['d']!=s2['d']:change(st['choice_changed'][a+'->'+b],zz[a],zz[b])
    assert all(len(set(rs))==len(rs) for rs in org['banks'].values()) and len(set(sum(org['banks'].values(),[])))==sum(map(len,org['banks'].values()))
    for a in bills:st['bill'][a].update(bills[a])
    st['verification']['all'].update(events=seq+1,episodes=count['episodes'],steps=count['steps'],eligible_held=n_elig)
    ls.append(dict(i=i,world=org['world'],eligible=n_elig,dual={m:v['both'] for m,v in heldlocal.items()},offered_rules=dict(source_rules),final=close['final_plans'],rule_changes={m:ruled[m] for m in A},deployment=close['kept']))
def main():
    torch.set_num_threads(1);start=read(R/'start.json');exit0=read(R/'exit.json');assert start['contract']==C and exit0['complete'] and exit0['done']==C['sources']
    for name,sha in start['inputs'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha
    s=defaultdict(aggregate);l=[];e={};w=[]
    for i in C['sources']:life(i,s,l,e,w)
    z=s['verification']['all'];assert {k:z[k] for k in ('episodes','steps')}==exit0['counts']
    assert all(v['n']==C['limits']['held_tasks'] for v in s['raw'].values())
    data={k:dict(v) for k,v in s.items()};data.update(lives=l,mechanism_examples=e,hypothesis_nominations=w,inputs=len(start['inputs']),native=exit0)
    dump('results.json',data)
    with (E/'comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['scope','policy','tasks','both','timely','intact'])
        for key in ('raw','installed','curve'):
            for m,v in s[key].items():wr.writerow([key,m,*(v[k] for k in ('n','both','timely','intact'))])
    print('matched',dict(z),'raw both',{m:v['both'] for m,v in s['raw'].items()},'inherit',dict(s['inherit']))
if __name__=='__main__':main()
