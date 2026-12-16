"""Re-read physical actions/terminal records and frozen weights. No environment, no training."""
import sys,math,json,csv,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations
from random import Random
import numpy as np
import torch
E=Path(__file__).resolve().parent;P=E.parent/'practiced_conditions_v338';R=E/'run1';ROOT=E.parents[2]
sys.path.insert(0,str(P))
from review338 import events,mask,input_at,prefix,stat,change,rel,net_eval,hashstate,choose,oldrows,read
C=read(E/'contract.json');F=('flat','context');A=('full','fresh');ALL=[m+'_'+a for m in F for a in A]
FORCED=('veto','closed','alt');PAIRS=list(combinations(range(4),2))
def counts():return defaultdict(Counter)
def cls(b,a):return 2 if rel(b,a)>0 else 3 if rel(b,a)<0 else int(a!=b)
def old_data(i):
    h={k:dict(v,id=k,stamp=0) for k,v in oldrows(i).items()}
    for e in events(P/'run1'/f'{i}.jsonl.gz'):
        if e['event']=='request':rq=e
        if e['event']=='observation':
            k='338:'+str(e['root']);s=rq['sites'][str(e['root'])];p=rq['probabilities']['directed'][str(e['root'])]
            y=e['ys'] if 'directed' in e['buyers'] else [e['ys'][0],None,None]
            h[k]=dict(id=k,x=s['x'],actions=s['actions'],ys=y,stamp=e['k'],p=p)
        if e['event']=='checkpoint' and e['cycle']==6:break
    return h
def binning(c,qs,ys):
    z=int(ys>=2);c.update(n=1,strict=z,**{['equal','trade','dst_gain','dst_loss'][ys]:1})
    for b in F:
        p=qs[b];c[b+'_brier_sum']+=(p-z)**2;c[b+'_pred_sum']+=p
def allocations(cells,focus,pp,method):
    bought=[]
    for group,u in cells:
        sc=np.array([q['red']*q[method] if (q:=focus[str(r)]) is not None else 0. for r in group])
        pr=.5/len(group)+.5*sc/sc.sum() if sc.sum()>0 else np.full(len(group),1/len(group))
        assert np.allclose(pr,[pp[str(r)] for r in group],rtol=1e-12,atol=1e-14)
        bought.append(group[min(len(group)-1,int(np.searchsorted(pr.cumsum(),u,'right')))])
    return bought
def execute(i):
    q0=read(R/f'{i}.json');history=old_data(i);hist={m:history.copy() for m in F};isets={};origin=None
    score=defaultdict(counts);dec={};bills=counts();paths={};practice={};decisions={};requests={};ret={};noms={};winners={};frozen={};both={};heldq=[]
    rules={};netcache={};snapshots={};records=[];samples={};cur={}
    with np.load(E.parent/'path_feedback_v337/run1/scale.npz') as ds:mu=ds['center'];sd=ds['scale']
    def state(b):
        if b not in snapshots:
            p=(P/'run1'/f"{i}_{b.split(':',1)[1]}.pt") if b.startswith('338:') else E.parent/'path_feedback_v337/run1'/f'{i}_end.pt' if b=='old_end' else R/f'{i}_{b}.pt'
            snapshots[b]=torch.load(p,weights_only=True,map_location='cpu')
        return snapshots[b]
    def base(b,rows):
        cache=netcache.setdefault(b,{});keys=[(tuple(q['x']),tuple(q['actions'])) for q in rows]
        need=list(dict.fromkeys(a for a in keys if a not in cache))
        for j in range(0,len(need),64):
            ss=need[j:j+64];sc=net_eval(state(b),[dict(x=x,actions=a) for x,a in ss])[0]
            cache.update((k,choose(s)) for k,s in zip(ss,sc))
        return np.asarray([cache[k] for k in keys])
    def side(h,x):return (np.tanh((np.asarray(x)-mu)/sd)@h['w'])>=h['cut']
    def audit_nominate(e):
        arm=e['arm'];m,a=arm.split('_');ep=e['ep'];issued=isets[m,ep];comp=e['comparison'];hh=hist[m];this=36+9*(ep-1)+1
        vals=[q for q in hh.values() if q['stamp'] and (a=='full' or q['stamp']>=this) and q['ys'][1] is not None]
        # all offers count, even zero signal or never bought
        offered=[q for q in hh.values() if q['stamp']>=this];bk=issued['base']['base']
        yy=np.full((len(vals),4),-1);aa=np.asarray([q['actions'] for q in vals]);bb=aa[np.arange(len(vals)),base(bk,vals)];yy[np.arange(len(vals))[:,None],aa]=[q['ys'] for q in vals]
        aa2=np.asarray([q['actions'] for q in offered]);bb2=aa2[np.arange(len(aa2)),base(bk,offered)]
        births=np.asarray([q['stamp'] for q in vals]);ws=1/np.asarray([q['p'] for q in vals]);x=np.array([q['x'] for q in vals]);xo=np.array([q['x'] for q in offered])
        assert [q['h'] for q in comp]==([q['id'] for q in issued['nodes']] if a=='full' else issued['fresh'])
        for q in comp:
            h=rules[q['h']];src,dst=h['src'],h['dst'];n=np.zeros((2,4),int);w=np.zeros((2,4));ss=w.copy()
            ix=np.where((births>=h['born'])&(bb==src)&(yy[:,dst]>=0))[0];oc=np.array([cls(b,z) for b,z in zip(yy[ix,dst],yy[ix,src])],int);s=side(h,x[ix]).astype(int)
            np.add.at(n,(s,oc),1);np.add.at(w,(s,oc),ws[ix]);np.add.at(ss,(s,oc),ws[ix]**2)
            assert np.array_equal(n,q['counts']) and np.allclose(w,q['w']) and np.allclose(ss,q['w2'])
            cov=int(((bb2==src)&(aa2==dst).any(1)&side(h,xo)).sum());assert cov==q['coverage']
            t=w[1].sum();Wt=w[1,2:].sum();ne=t*t/ss[1].sum() if t else 0.;nd=Wt**2/ss[1,2:].sum() if Wt else 0.
            avg=(1+(nd*w[1,2]/Wt if Wt else 0))/(2+nd);rd=avg*(1-avg)/(3+nd)**2
            assert np.allclose(q['rank'],[(cov/216)*(w[1,2]-w[1,3])/t*ne/(ne+2) if t else 0.,rd*cov/216,h['discovery_score']])
            score['verified'][arm]['ledger_rows']+=1
        rid=max(comp,key=lambda q:q['rank'])['h'] if comp else None;assert e['draft']==dict(base=bk,rules=[rid] if rid else [])
        noms[arm,ep]=e;c=score['nominate'][arm];c['cycles']+=1;c['not_current_generation']+=int(rid is not None and rid not in issued['fresh'])
        if rid:
            info=next(q for q in comp if q['h']==rid);c['first_issued_earlier']+=int(rules[rid]['born']<this);c['no_positive_signed_score']+=int(info['rank'][0]<=0)
    for line,e in enumerate(events(R/f'{i}.jsonl.gz')):
        assert e['seq']==line;t=e['event'];ph,k,m,tag,r=[e.get(s) for s in ('phase','k','arm','tag','root')];key=ph,k,m,tag,r
        if t=='origin':
            origin=e;assert origin['seed']==C['seed']+i
            ms=[n for b in origin['banks'].values() for n in b];assert len(ms)==len(set(ms))
        elif t=='path':
            tr=e['trace'];z=mask(tr);assert z==e['Z'] and 1<=len(tr)<=14 and all(j==q['at']['t'] for j,q in enumerate(tr))
            assert key not in paths;paths[key]=(z,len(tr),hashlib.sha256(json.dumps(tr,separators=(',',':')).encode()).digest());last=(key,tr)
            score['physical'][ph].update(episodes=1,steps=len(tr))
            for a in e['charged']:bills[a].update(episodes=1,steps=len(tr))
            if ph=='practice':practice[m,r]=e
            if ph=='curve':stat(score['curve'][f'{k}_{m}'],z)
        elif t=='choice':
            assert last[0]==key;s=e['site']
            if ph=='held':decisions[key]=s
            if s:
                tr=last[1];act=s['actions'];assert len(set(act))==3 and input_at(tr,s['t'])==s['x'] and act[s['d']]==tr[s['t']]['at']['action']
        elif t=='issued':
            ep=e['ep'];isets[m,ep]=e;ids=[]
            for h in e['nodes']:rules[h['id']]=h
            assert len(set((h['src'],h['dst'],tuple(h['w']),h['cut']) for h in e['nodes']))==len(e['nodes'])
            for h in e['rules']:
                for w,sg in (('witness_for',1),('witness_against',-1)):
                    q=hist[m][h[w]];aa=q['actions'];ys=q['ys'];assert rel(ys[aa.index(h['dst'])],ys[aa.index(h['src'])])==sg and side(h,q['x'])==(sg==1)
                score['verified'][m]['opposite_witness_pairs']+=1
        elif t=='request':
            assert all(('practice',k,'shared','K',u) not in paths for u in e['roots'])
            requests[k]=e;practice={};names=[u for u in e['roots'] if str(u) in e['sites']];rnd=Random(origin['seed']*733+k);rnd.shuffle(names);ll=min(8,len(names))
            assert e['cells']==[[names[j::ll],rnd.random()] for j in range(ll)] and all(s['t']==s['steps_so_far'] for s in e['sites'].values())
            for m in F:
                for method in F:
                    p=allocations(e['cells'],e['focus'][m],e['propensity'][m][method],method)
                    if method==m:assert p==e['bought'][m]
                score['ask'][m].update(encountered=len(e['roots']),offered=len(names),bought=len(e['bought'][m]),offered_question=sum(z is not None for z in e['focus'][m].values()))
        elif t=='answer':
            rq=requests[k];site=rq['sites'][str(r)];ref=practice['shared',r];ys=[ref['Z'],None,None]
            assert rq['seq']<ref['seq']<line and input_at(ref['trace'],site['t'])==site['x']
            buyers=[m for m in F if r in rq['bought'][m]];assert buyers==e['buyers']
            if buyers:
                for j,name in enumerate(('closed','alt'),1):
                    alt=practice[name,r];prefix(ref,alt,site['t'],site['actions'][j]);assert alt['seq']<line and alt['charged']==[m+'_'+a for m in buyers for a in A];ys[j]=alt['Z']
            assert ys==e['ys']
            for m in F:
                nm='339:'+str(r);assert nm not in hist[m]
                hist[m][nm]=dict(id=nm,x=site['x'],actions=site['actions'],ys=ys if m in buyers else [ys[0],None,None],p=rq['propensity'][m][m][str(r)],stamp=k+36)
                if m not in buyers:continue
                for y in ys[1:]:change(score['branch_cost'][m],ys[0],y)
                h=rq['focus'][m][str(r)]
                if h is None:score['ask'][m]['bought_no_question']+=1;continue
                rule=rules[h['h']];a=site['actions'];assert sorted([rule['src'],rule['dst']])==h['pair'] and sorted([a[z] for z in h['roles']])==h['pair']
                y=cls(ys[a.index(rule['dst'])],ys[a.index(rule['src'])]);binning(score['ask_results'][m],h,y);binning(score['ask_by_side'][f"{m}_{h['side']}"],h,y)
        elif t=='nominate':audit_nominate(e)
        elif t=='end_fit':
            assert hashstate(state(e['base']))==e['hash'];score['verified'][m]['backbone_updates']+=e['updates']
        elif t=='forecast_fit':score['verified'][m]['after_purchase_updates']+=e['updates']
        elif t=='inherit':
            ep=e['ep'];f,a=m.split('_');g=Counter(current=0,neural=0,draft=0);nom=noms[m,ep]
            for r0 in origin['banks']['whole'][(ep-1)*48:ep*48]:
                sub=lambda tag:paths['whole',ep,f,tag,r0][0]
                for name,role in (('draft',a+'_draft'),('neural','neural')):g[name]+=rel(sub(role),sub(a+'_current'))
            winner=max(('current','neural','draft'),key=g.get);assert g==e['gains'] and winner==e['winner']
            kept=({'draft':nom['draft'],'current':nom['previous'],'neural':{'base':f+'@'+str(ep),'rules':[]}})[winner];assert kept==e['kept']
            if ep>1:assert nom['previous']==cur[m]
            cur[m]=kept;winners[m,ep]=winner;score['inherit'][m][winner]+=1
            fresh=bool(nom['draft']['rules']) and nom['draft']['rules'][0] in isets[f,ep]['fresh'];old=bool(nom['draft']['rules']) and not fresh
            if old:score['nominate'][m]['old_draft_adopted']+=int(winner=='draft')
            records.append(dict(source=i,cycle=ep,arm=m,nominated=nom['draft'],old_not_reissued=old,gains=dict(g),winner=winner,kept=kept))
        elif t=='checkpoint':assert all(e['bill'][a]==bills[a] for a in (*ALL,'online'))
        elif t=='retain':ret[m]=e['verdict']
        elif t=='frozen':
            frozen=e;st=torch.load(R/f'{i}_{m}_head.pt',map_location='cpu',weights_only=True);assert hashstate(st)==e['weights']
            both[m]=frozen;dec[m]={n:v.numpy().astype('d') for n,v in st.items()}
        elif t=='held_questions':heldq.append(e)
    assert sum(v['episodes'] for v in score['physical'].values())==q0['counts']['episodes'] and sum(v['steps'] for v in score['physical'].values())==q0['counts']['steps']
    assert dict(bills)==q0['bill'] and len({v['episodes'] for v in bills.values()})==1
    for m,b in bills.items():score['charged'][m].update(b)
    held=origin['banks']['held'];get=lambda r,m,tag='policy',ph='held':paths[ph,None,m,tag,r]
    for m in C['policies']:
        y=[get(r,'anchor',ph='panel')[0] for r in origin['banks']['panel']];z=[get(r,m,ph='panel')[0] for r in origin['banks']['panel']]
        role='draft' if any(b!=a for a,b in zip(y,z)) and all(not a&~b for a,b in zip(y,z)) else 'current'
        assert ret[m]['role']==role==q0['kept'][m] and ret[m]['profiles']=={'current':y,'draft':z};score['retained'][m][role]+=1
    comparisons=[('flat_full','context_full'),('context_fresh','context_full'),('flat_fresh','flat_full'),('context_net','context_full'),('flat_net','flat_full'),('online','context_full'),
                 ('start_policy','context_full'),('start_net','context_net'),('half_full','context_full'),('half_fresh','context_fresh'),('half_net','context_net'),('base','context_full')]
    offers={};outcomes={}
    for r in held:
        result={m:get(r,m)[0] for m in C['held']};s=decisions['held',None,'veto','policy',r]
        for m,z in result.items():stat(score['raw'][m],z)
        for m in C['policies']:
            u=m if q0['kept'][m]=='draft' else 'anchor';assert get(r,m,'installed')==get(r,u);stat(score['installed'][m],get(r,m,'installed')[0])
        for a,b in comparisons:change(score['paired'][a+' -> '+b],result[a],result[b])
        if not s:continue
        offers[r]=s;outcomes[r]=[result[a] for a in FORCED];yy=outcomes[r]
        for m in [*ALL,'half_full','half_fresh','context_net','flat_net','start_policy','start_net','half_net']:
            ss=decisions['held',None,m,'policy',r];assert ss['x']==s['x'] and ss['actions']==s['actions'] and get(r,m)==get(r,FORCED[ss['d']])
            b=ss['scores']['neural_pick'];j=ss['d'];c=score['rule_firing'][m];c['offered']+=1
            if j==b:continue
            assert ss['scores']['fired'];change(c,yy[b],yy[j]);d=rel(yy[j],yy[b])
            if d: samples.setdefault(m+'_'+str(d),dict(source=i,root=r,t=s['t'],before=yy[b],after=yy[j],actions=[s['actions'][b],s['actions'][j]],rule=ss['scores']['fired']))
    # Scored only after practice. For each frozen question stream hold sites, focal claim and cells identical for both allocation laws.
    for e in heldq:
        m=e['arm'];fr=both[m];w=dec[m];cnt=np.array(fr['pair_count']);avg=(1+cnt)/(4+cnt.sum(1,keepdims=True));ns=fr['rules'];red=np.array(fr['red'])
        probs=e['prob'];focus=e['focus'];roots=[int(k) for k in focus];assert roots==[r for r in held[e['ix']:e['ix']+24] if r in offers]
        bp=base(fr['base']['base'],[offers[r] for r in roots]) if roots else []; observed={}
        for r,j0 in zip(roots,bp):
            s=offers[r];a=s['actions'];sel=a[j0];z=np.tanh((np.array(s['x'])-mu)/sd);best=-1;ix=-1
            for j,h in enumerate(ns):
                if sel==h['src'] and h['dst'] in a:
                    inside=int(z@h['w']>=h['cut']);v=red[j,inside]
                    if v>best:ix,ss,best=j,inside,v
            f=focus[str(r)];assert (ix>=0)==(f is not None)
            if ix<0:observed[r]=0;continue
            h=ns[ix];assert (h['id'],ss)==(f['h'],f['side']) and np.isclose(best,f['red'])
            lo,hi=sorted((h['src'],h['dst']));lp=a.index(lo);hp=a.index(hi);idx=PAIRS.index((lo,hi))
            feat=np.r_[z,np.eye(6)[idx],np.eye(3)[lp],np.eye(3)[hp],np.eye(4)[a[3-lp-hp]]]
            logit=(np.tanh(feat@w['0.weight'].T+w['0.bias'])@w['2.weight'].T+w['2.bias'])+np.log(avg[idx]);p=np.exp(logit-logit.max());p/=p.sum()
            assert np.isclose(avg[idx,2:].sum(),f['flat']) and np.isclose(p[2:].sum(),f['context'],atol=3e-6)
            ys=outcomes[r];y=cls(ys[a.index(h['dst'])],ys[a.index(h['src'])]);observed[r]=int(y>=2);binning(score['frozen_forecast'][m],f,y)
        sc=score['same_questions_yield'][m]
        for method in F:
            allocations(e['cells'],focus,probs[method],method);sc[method+'_expected_strict']+=sum(probs[method][str(r)]*v for r,v in observed.items())
            sc[method+'_expected_questions']+=sum(probs[method][k] for k,f in focus.items() if f is not None)
        sc.update(draws=len(e['cells']),sites=len(roots),strict_available=sum(observed.values()),oracle_cells_with_strict=sum(any(observed[r] for r in cell) for cell,u in e['cells']))
    # Test the isolated switch, not its changing neural foundation, on physically measured K/O/N; no proposal chosen on held.
    rs=list(offers);rows=[offers[r] for r in rs];acts=np.array([q['actions'] for q in rows]);xx=np.array([q['x'] for q in rows]);rr=np.arange(len(rs))
    for rec in records:
        pl=rec['nominated'];b=base(pl['base'],rows);c=Counter();outer=Counter()
        if pl['rules']:
            h=rules[pl['rules'][0]];inside=side(h,xx);ix=np.where((acts[rr,b]==h['src'])&(acts==h['dst']).any(1))[0]
            for l in ix:
                yy=outcomes[rs[l]];change(c if inside[l] else outer,yy[b[l]],yy[rows[l]['actions'].index(h['dst'])])
        rec['separate_rule_held']=c;rec['same_pair_outside_held']=outer;sc=score['nominated_rule_diagnostic'][rec['arm']];sc['repeated_nominations']+=1;sc['positive_net']+=int(c['strict_gain']>c['strict_loss']);sc['negative_net']+=int(c['strict_gain']<c['strict_loss'])
        if c['n'] and outer['n']:
            ing=c['strict_gain']-c['strict_loss'];outg=outer['strict_gain']-outer['strict_loss']
            sc['both_sides_present']+=1;sc['inside_rate_higher']+=int(ing*outer['n']>outg*c['n']);sc['opposite_signed_net']+=int(ing>0 and outg<0)
    score['verified']['stored'].update(events=line+1,paths=len(paths),distinct_root_actions=len(offers),base_decisions=sum(len(cc) for cc in netcache.values()))
    return dict(source=i,world=q0['world'],score=score,choices=records,examples=samples)
def gather():
    end=read(R/'exit.json');assert end['complete']
    src=[execute(i) for i in C['sources']];pool=defaultdict(counts)
    for s in src:
        for g,t in s['score'].items():
            for m,c in t.items():pool[g][m].update(c)
    assert all(v['n']==C['limits']['held_roots'] for v in pool['raw'].values())
    assert end['counts']=={k:sum(v[k] for v in pool['physical'].values()) for k in ('episodes','steps')}
    obj=dict(run=end,pooled=pool,sources=src)
    with (E/'results.json').open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['scope','arm','n','both','timely','intact'])
        for s in ('raw','installed','curve'):
            for m,c in pool[s].items():w.writerow([s,m,*(c[k] for k in ('n','both','timely','intact'))])
    print('verified',end['counts'],'bought',[pool['ask'][f]['bought'] for f in F],'independent sources',len(src),flush=True)
if __name__=='__main__':gather()
