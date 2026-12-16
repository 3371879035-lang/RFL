"""Independent stored-path and decision reconstruction. Does not import the runner, model or simulator."""
import sys,json,gzip,csv,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
import numpy as np
E=Path(__file__).resolve().parent;R=E/'run1';U=E.parent/'path_feedback_v337'
sys.path.insert(0,str(U))
from review337 import read,events,mask,input_at,stat,change,rel
C=read(E/'contract.json');SG=C['schedule'];METHOD=('served','draft','half_served','half_draft','warm','no_wait','ordinary','ordinary_draft','yoke_smart','yoke_random')
def counts():return defaultdict(Counter)
def dg(z,y,g):return int(not (z&~y) and bool((y&~z)&g))-int(bool(z&~y))
def td(tr):return hashlib.sha256(json.dumps(tr,sort_keys=True,separators=(',',':')).encode()).digest()
def nmt(x):return 'none' if x is None else x
def theta(z):
    x=np.exp(z-np.max(z,axis=-1,keepdims=True));return x/x.sum(axis=-1,keepdims=True)
class Weights:
    def __init__(self,i,mu,sd):self.i=i;self.mu=np.array(mu);self.sd=np.array(sd);self.states={};self.cache={}
    def get(self,n,site):
        key=(n,tuple(site['x']),site['a']);v=self.cache.get(key)
        if v is not None:return v
        if n not in self.states:
            with np.load(R/f'{self.i}_{n}.npz') as f:self.states[n]=dict(f.items())
        w=self.states[n];x=site['x'];a=site['a'];u=np.r_[np.tanh((np.array(x)-self.mu)/self.sd),np.eye(4)[a]].astype('f')
        for j in (0,2):u=np.tanh(w[f'{j}.weight']@u+w[f'{j}.bias'])
        h=w['4.weight']@u+w['4.bias'];live=int(x[8])+2*int(x[9]);valid=[k for k in range(4) if not k&~live]
        bs=[b for b in range(4) if b!=a]
        if n.startswith('o'):
            p=theta(h.reshape(5,4)[:,valid]);values=np.sum(p*np.array([int(y).bit_count() for y in valid]),axis=1)
            b=max(bs,key=lambda j:values[j]);ans=dict(b=b,g=None,adv=values[b]-values[4],now=values[b],wait=values[4])
        else:
            pn=theta(h[:4][valid]);cp=theta(np.take(h[4:68].reshape(4,4,4)[:,valid,:],valid,axis=2))
            qs={};res={};harm={};risk={}
            for g in (g for g in (1,2) if g&live):
                for b in bs:
                    pg=ph=0.
                    for j,z0 in enumerate(valid):
                        for l,y in enumerate(valid):
                            p=float(pn[j])*float(cp[b,j,l]);pg+=p*int((dg(z0,y,g)>0));ph+=p*int(bool(z0&~y))
                    qs[g,b]=pg-ph;res[g,b]=pg;harm[g,b]=ph
                risk[g]=sum(float(v) for z0,v in zip(valid,pn) if not z0&g)
            g,b=max(qs,key=qs.get);ww=float(np.tanh(h[-1]));ans=dict(b=b,g=g,adv=qs[g,b]-max(0,ww),now=qs[g,b],wait=ww,risk=risk[g],rescue=res[g,b],harm=harm[g,b])
        self.cache[key]=ans;return ans
def match_scores(ref,p):
    assert p['b']==ref['b'] and p['g']==ref['g'],(p,ref)
    for key,value in ref.items():
        if key not in ('b','g'):assert math.isclose(p[key],value,abs_tol=2e-5), (p,ref)
def analysis(i):
    b=defaultdict(counts);gains=[];examples={};counter=Counter();bills=counts();stored={};choices={};offers={};hashes={};previous={'paired':None,'ordinary':None};whole={};num=0;oc=set();paths={};forks={};sets={};ticket={};lastq={};weights_checks=0;heldclose=False;freeze=None;chrono=None;tiles={}
    source=read(R/f'{i}.json')
    def get(ph,r,role):return stored[ph,r,role]
    def check(q,t,a,ref,y,path):
        assert path[:t]==ref[:t] and path[t]['at']['x']==ref[t]['at']['x'] and path[t]['at']['action']==a and a!=ref[t]['at']['action'] and y==mask(path)
    for n,e in enumerate(events(R/f'{i}.jsonl.gz')):
        assert n==e['seq'];k=e['event'];ph,r,role=[e.get(s) for s in ('phase','root','role')]
        if k=='weights':
            assert freeze is None;name=e['name']
            with np.load(R/f'{i}_{name}.npz') as st:
                hh=hashlib.sha256()
                for j in sorted(st):hh.update(j.encode());hh.update(st[j].tobytes())
                assert hh.hexdigest()==e['sha']
            hashes[name]=e['sha']
        elif k=='origin':
            org=e;w=Weights(i,*e['scale']);assert e['seed']==C['seed']+i
            rr=sum(e['banks'].values(),[]);assert len(rr)==len(set(rr));rg=Random(e['seed']*391+33)
        elif k=='commit':assert (ph,r,role) not in lastq;lastq[ph,r,role]=(n,e['choice'])
        elif k=='yoked_commit':ticket[r,e['role']]=e['choice']
        elif k=='path':
            tr=e['trace'];z=e['Z'];s0=e['choice'];assert mask(tr)==z and len(tr)<=14 and all(s['at']['t']==j for j,s in enumerate(tr))
            counter.update(episodes=1,steps=len(tr));b['phases'][ph].update(episodes=1,steps=len(tr))
            for arm in e['charge']:bills[arm].update(episodes=1,steps=len(tr))
            key=(ph,r,role);model=(e.get('extra') or {}).get('model');slots=e['offers']
            for site in slots:
                t=site['t'];assert input_at(tr,t)==site['x'] and (site['x'][8] or site['x'][9])
                switched=s0 is not None and s0['t']==t;assert tr[t]['at']['action']==(s0['b'] if switched else site['a'])
                if ph=='held' and 'pred' in site:match_scores(w.get(model,site),site['pred']);weights_checks+=1
            assert len({s['t'] for s in slots})==len(slots)
            if s0 is not None:
                assert slots[-1]['t']==s0['t'] and s0['a']!=s0['b']
                if role not in ('fork','yoke_smart','yoke_random'):assert lastq.pop(key)[1]==s0
            else:assert key not in lastq
            if ph in ('practice','diagnostic') and role=='fork':
                t,a=e['extra']['t'],e['extra']['b'];native=paths[r][1];check(e,t,a,native,z,tr);assert s0['t']==t and s0['b']==a;assert (r,t,a) not in forks
                forks[r,t,a]=(z,td(tr))
                if ph=='practice':change(b['trial_cost']['all_alternatives'],paths[r][0],z)
                else:assert heldclose
            else:
                assert key not in stored;stored[key]=(z,td(tr));choices[key]=s0
                if ph=='practice' and role=='native' or ph=='held' and role=='parent':paths[r]=(z,tr,slots)
                if ph=='ordinary':assert r not in oc;oc.add(r)
                if ph=='whole':whole[r,role]=z
            if ph=='held' and role.startswith('yoke'):
                signed=ticket.get((r,role));assert (s0 is None)==(signed is None)
                if signed:assert all(signed[key]==s0[key] for key in ('x','a','t','b','g')) and e['extra']['ticket']==signed
        elif k=='feedback':
            z,tr,ss=paths[r];assert z==e['z'] and ss==e['sites'];wait=0
            for s,y,vv in reversed(list(zip(ss,e['ys'],e['wait'],strict=True))):
                a=s['a'];assert vv==wait and y[a]==z and all(y[j]==forks[r,s['t'],j][0] for j in range(4) if a!=j)
                pred=w.get(e['policy'],s)
                if pred['adv']>0:wait=dg(z,y[pred['b']],pred['g'])
            dec=choices['practice',r,'live']
            assert get('practice',r,'live')==(get('practice',r,'native') if not dec else forks[r,dec['t'],dec['b']])
            b['label']['all'].update(practice_roots=1,opportunities=len(ss),continue_labels=len(e['wait']))
            for s in ss:
                for j in range(4):
                    if j!=s['a']:del forks[r,s['t'],j]
            del paths[r]
        elif k=='train':
            assert freeze is None and all(e['bill'][arm]==bills[arm] for arm in bills)
            assert bills['paired']['episodes']==bills['ordinary']['episodes'] and e['ordinary_roots']==len(oc)
            for arm,fit in zip(('paired','ordinary'),e['fit']):assert fit['steps']==72;b['fit'][arm]['new_optimizer_steps']+=fit['steps']
        elif k=='inherit':
            arm=e['arm'];ep=e['cycle'];idx=org['banks']['whole'][(ep-1)*48:ep*48];g=Counter(inc=0,draft=0,parent=0)
            for rt in idx:
                old=whole[rt,arm+'_inc'];g['parent']+=rel(whole[rt,'parent'],old);g['draft']+=rel(whole[rt,arm+'_draft'],old)
            sel=max(('inc','parent','draft'),key=g.get);assert previous[arm]==e['old'] and g==e['gains'] and sel==e['winner']
            expected={'inc':previous[arm],'parent':None,'draft':e['draft']}[sel];assert expected==e['served'];previous[arm]=expected;b['adoptions'][arm][sel]+=1;gains.append(e)
        elif k=='freeze':freeze=e['models'];assert freeze['served']==previous['paired'] and freeze['ordinary']==previous['ordinary']
        elif k=='risk_set':
            pool=e['pool'];pick=e['random'];sm=e['smart'];t=e['t'];assert pick==rg.sample(pool,len(sm)) and len(sm)==min(len(e['wanted']),len(pool)) and sm==e['wanted'][:len(sm)]
            sets[e['batch'],t]=e;b['frequency']['all'].update(wanted=len(e['wanted']),matched=len(sm),clipped=len(e['wanted'])-len(sm))
        elif k=='all_held_choices_closed':
            assert e['roots']==len(org['banks']['held']);heldclose=True
        elif k=='field_answer':
            assert heldclose;z,tr,ss=paths[r];ys=e['ys'];assert z==e['z'] and ss==e['sites'] and len(ss)==len(ys)
            idx={s['t']:j for j,s in enumerate(ss)};op={};pairp=[];word=[]
            for j,(s,yy) in enumerate(zip(ss,ys)):
                a=s['a'];assert yy[a]==z and all(forks[r,s['t'],b0][0]==yy[b0] for b0 in range(4) if b0!=a)
                op[s['t']]={(b0,gg) for b0 in range(4) for gg in (1,2) if dg(z,yy[b0],gg)>0}
                p=w.get(freeze['draft'],s);word.append(p);y=yy[p['b']];g=p['g'];pairp.append(dg(z,y,g)>0)
                c=b['forecast']['all_natural_sites'];c['n']+=1
                for key,truth in [('risk',not z&g),('rescue',dg(z,y,g)>0),('harm',bool(z&~y))]:
                    c[key+'_events']+=int(truth);c[key+'_pred_sum']+=p[key];c[key+'_brier_sum']+=(p[key]-truth)**2
            some=any(op.values());timely_good=[t for t,ops in op.items() if ops]
            b['ceilings']['all'].update(roots=1,legal_sites=len(ss),any_legal=int(bool(ss)),can_rescue=int(some),
                roots_model_move_would_work_at_some_time=int(any(pairp)),sites_can_rescue=sum(bool(xx) for xx in op.values()),sites_head_action_rescues=sum(pairp))
            stat(b['performance']['parent'],z)
            for m in METHOD:
                key=('held',r,m);y,dig=get(*key);c=b['outcomes'][m];change(c,z,y);stat(b['performance'][m],y);s=choices[key];c['recoverable_roots']+=int(some)
                if s is None:
                    assert dig==get('held',r,'parent')[1];c['missed_without_acting']+=int(some);continue
                tt=s['t'];j=idx[tt];a=s['a'];bb=s['b'];g=s['g'];hh=ss[j];assert s['x']==hh['x'] and s['a']==hh['a'] and (y,dig)==forks[r,tt,bb]
                c.update(actions=1,acted_step_sum=tt,acted_unchanged=int(y==z),harmed_any=int(bool(z&~y)),acted_no_possible_rescue_in_episode=int(not some))
                here=op[tt];c['at_rescuable_time']+=int(bool(here))
                if g is not None:
                    right=bool(dg(z,y,g)>0);target_pos=any(gg==g for b0,gg in here)
                    c['at_rescuable_goal']+=int(target_pos);c['declared_goal_rescued']+=int(right);c['other_strict_gain']+=int(rel(y,z)>0 and not right)
                    c['chosen_goal_not_actually_at_risk']+=int(bool(z&g))
                else:right=rel(y,z)>0;target_pos=bool(here)
                if some and not right:
                    if here:c['missed_move_or_goal_at_right_time']+=1
                    elif tt<min(timely_good):c['early_only_miss']+=1
                    elif tt>max(timely_good):c['late_only_miss']+=1
                    else:c['between_rescuable_times_miss']+=1
                if right and m in ('served','draft') or ((z&~y) and m=='served'):
                    exkey=m+('_rescued' if right else '_harm');examples.setdefault(exkey,dict(source=i,root=r,t=tt,wanted=g,from_action=a,to_action=bb,
                      native=z,actual=y,actual_at_same_time=ys[j],forecast=s.get('pred'),free_times=list(idx)))
                if m=='draft' and ss:
                    # Exact post-run comparison: same roots chosen, same count, uniformly random among root's legal times.
                    l=b['retrospective_uniform_time']['draft'];l['changed_roots']+=1;l['uniform_expected_rescues']+=np.mean(pairp);l['model_actual_rescues']+=int(right)
                    l['uniform_expected_harm']+=np.mean([bool(z&~yy[p['b']]) for yy,p in zip(ys,word)]);l['model_actual_harm']+=int(bool(z&~y))
            for a,bn in [('yoke_random','yoke_smart'),('ordinary','served'),('warm','draft'),('no_wait','draft'),('half_draft','draft'),('half_served','served'),('parent','served')]:
                change(b['paired'][a+'->'+bn],get('held',r,a)[0],get('held',r,bn)[0])
            tiles[r]=ss
        elif k=='end':
            assert source['counts']==counter==e['counts'] and len(oc)==source['ordinary_episodes'];assert source['bill']==bills and not lastq
    # Match the two concurrent arms against all actually legal, already reached pre-action frames; no oracle about future time.
    rr=org['banks']['held']
    for k in range(0,len(rr),24):
        alive=rr[k:k+24];taken=[set(),set()]
        for t in range(14):
            e=sets[alive[0],t];actual={r:next((s for s in tiles[r] if s['t']==t),None) for r in alive};actual={r:s for r,s in actual.items() if s}
            assert list(actual)==e['eligible'];ss=[r for r,s in actual.items() if r not in taken[0] and w.get(freeze['draft'],s)['adv']>0]
            ss.sort(key=lambda r:-w.get(freeze['draft'],actual[r])['adv'])
            assert e['wanted']==ss and e['pool']==[r for r in actual if r not in taken[1]]
            for j,key in enumerate(('smart','random')):
                for r in e[key]:
                    chosen=ticket[r,'yoke_'+key];p=w.get(freeze['draft'],actual[r])
                    assert chosen['t']==t and chosen['b']==p['b'] and chosen['g']==p['g']
                taken[j].update(e[key])
    assert b['outcomes']['yoke_smart']['actions']==b['outcomes']['yoke_random']['actions']==b['frequency']['all']['matched']
    for name,c in b['outcomes'].items():
        assert c['n']==len(rr)
        rescued=c['declared_goal_rescued'] if name not in ('ordinary','ordinary_draft') else c['strict_gain']
        assert rescued+c['missed_without_acting']+c['missed_move_or_goal_at_right_time']+c['early_only_miss']+c['late_only_miss']+c['between_rescuable_times_miss']==c['recoverable_roots']
    for arm,c in bills.items():b['charges'][arm].update(c)
    b['verified']['stored'].update(events=n+1,paths=counter['episodes'],steps=counter['steps'],held_forecasts=weights_checks,
                                  unique_ordinary=len(oc),native_held_roots=len(rr),warm_sites=org['warm_roots'])
    return dict(source=i,world=org['world'],parent=org['parent'],models=freeze,parameters=org['parameters'],stats=b,whole=gains,examples=examples)
def main():
    end=read(R/'exit.json');assert end['complete'];total=defaultdict(counts);ss=[]
    for i in range(8):
        s=analysis(i);ss.append(s)
        for g,rr in s['stats'].items():
            for k,v in rr.items():total[g][k].update(v)
    assert sum(v['episodes'] for v in total['phases'].values())==end['cost']['episodes'] and sum(v['steps'] for v in total['phases'].values())==end['cost']['steps']
    with (E/'results.json').open('x',encoding='utf8') as f:json.dump(dict(native=end,pooled=total,sources=ss),f,indent=2,ensure_ascii=False,allow_nan=False)
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);header=['n','actions','declared_goal_rescued','strict_gain','harmed_any','strict_loss','trade','acted_unchanged','at_rescuable_time','missed_without_acting','missed_move_or_goal_at_right_time','early_only_miss','late_only_miss','between_rescuable_times_miss']
        wr.writerow(['arm',*header,'both','timely','intact'])
        for a in METHOD:
            c=total['outcomes'][a];w=total['performance'][a];wr.writerow([a,*[(c[k] if 'ordinary' not in a or k!='declared_goal_rescued' else '') for k in header],*(w[k] for k in ('both','timely','intact'))])
    print('verified',total['verified']['stored'],'opportunities',total['ceilings']['all'],'matched',total['frequency']['all'],flush=True)
if __name__=='__main__':main()
