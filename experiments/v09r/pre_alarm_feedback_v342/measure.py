"""Stored-path audit: no training or simulator imports. Reconstruct policies, receipts and comparisons."""
import sys,csv,json,hashlib
from collections import defaultdict,Counter
from pathlib import Path
from random import Random
import numpy as np
E=Path(__file__).resolve().parent;R=E/'run1';P=E.parent/'tried_intent_v341';sys.path.insert(0,str(P))
from read341 import read,events,mask,input_at,category,cmp,rel,NewWeights
from review340 import Weights
C=read(E/'contract.json');AA=('directed','random','ordinary')
def write(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def dig(a):return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(',',':')).encode()).digest()
def soft(a):
    w=np.exp(a-a.max(axis=-1,keepdims=True));return w/w.sum(-1,keepdims=True)
Z=np.arange(4)[:,None];Y=np.arange(4)[None,:];H=(Z&~Y)!=0
G=np.stack([((Y&~Z&g)!=0)&~H for g in (1,2)])
class Brain:
    def __init__(self,i,mu,sd):self.i=i;self.mu=np.array(mu);self.sd=np.array(sd);self.mem={};self.cache={}
    def ask(self,name,s,full=False):
        kk=(name,tuple(s['x']),s['a'])
        if not full and kk in self.cache:return self.cache[kk]
        if name not in self.mem:
            with np.load(R/f'{self.i}_{name}.npz') as n:self.mem[name]=dict(n.items())
        w=self.mem[name];x=s['x'];a=s['a'];u=np.r_[np.tanh((np.array(x)-self.mu)/self.sd),np.eye(4)[a]].astype('f')
        for j in (0,2):u=np.tanh(w[f'{j}.weight']@u+w[f'{j}.bias'])
        l=w['4.weight']@u+w['4.bias'];alive=int(x[8])+2*int(x[9]);bad=(np.arange(4)&~alive)!=0
        pn=soft(np.where(bad,-1e9,l[:4]));cond=soft(np.where(bad[None,None,:],-1e9,l[4:].reshape(5,4,4)))
        joint=pn[None,:,None]*cond
        rescue=(joint[None]*G[:,None]).sum((2,3));harm=(joint*H).sum((1,2))
        if full:return rescue,harm
        u=rescue-harm;bs=[b for b in range(4) if b!=a];gs=[j for j in (0,1) if alive&(1<<j)]
        if name[0]=='o':
            py=joint.sum(1);means=py@np.array([0,1,1,2],dtype='f');b=max(bs,key=lambda b:means[b]);wait=means[4];adv=means[b]-wait
            j=max(gs,key=lambda j:(py[b]-py[4])[(np.arange(4)&(1<<j))!=0].sum())
        else:
            delta=u[:,:4]-np.maximum(0.,u[:,4,None]);j,b=max(((j,b) for j in gs for b in bs),key=lambda p:delta[p]);adv=delta[j,b];wait=u[j,4]
        q=dict(b=b,g=1<<j,adv=float(adv),wait=float(wait),rescue=float(rescue[j,b]),harm=float(harm[b]))
        self.cache[kk]=q;return q
def scores_same(q,p):
    assert q['g']==p['g'] and q['b']==p['b']
    assert all(abs(q[k]-p[k])<2e-6 for k in ('adv','wait','rescue','harm'))
def utility(z,y,g):return -1 if z&~y else int(bool((y&~z)&g))
def source(i):
    S=defaultdict(Counter);V0=S['verified'];cost=Counter();bill=defaultdict(Counter);num=-1;fits=[];weights=set()
    preq={};lives={k:'B' for k in AA};wins=[];ballots=defaultdict(lambda:Counter(inc=0,base=0,draft=0));wcur={};base={};held=defaultdict(dict)
    ticks=[];ticket={};paths={};obs={};fork={};fields=defaultdict(dict);tset=defaultdict(set);examples={}
    frozen=None;sealed=False;origin=None;selected=Counter();ordroots=set();lastweight=0;closedanswers=set()
    for e in events(R/f'{i}.jsonl.gz'):
        num+=1;assert num==e['seq'];ev=e['event'];r=e.get('r');ph=e.get('ph');role=e.get('role');key=ph,r,role
        if ev=='weights':
            assert frozen is None
            with np.load(R/f"{i}_{e['key']}.npz") as w:
                h=hashlib.sha256()
                for k in sorted(w):h.update(k.encode());h.update(w[k].tobytes())
                assert h.hexdigest()==e['sha']
            weights.add(e['key'])
        elif ev=='origin':
            origin=e;prior,installed=e['original'];assert prior==read(E.parent/'live_reaction_v340'/'run1'/f'{i}.json')['models']['served'] and installed==read(P/'run1'/f'{i}.json')['models']['served']
            brain=Brain(i,*e['scale']);older=Weights(i,*e['scale']);keep=NewWeights(i);sd=e['seed']*179
        elif ev=='allocation':
            assert not sealed and ((ph=='held')==(frozen is not None));ticks.append((len(fits),e))
        elif ev=='ticket':
            assert (ph,r,e['arm']) not in ticket and ticks[-1][1]['t']==e['t'] and ticks[-1][1]['batch']==e['batch']
            a=e['ticket'];assert a['t']==e['t'];scores_same(brain.ask(e['net'],a),e['forecast'])
            assert a['b']==e['forecast']['b'] and a['g']==e['forecast']['g']
            ticket[ph,r,e['arm']]=e;selected[ph,e['arm']]+=1;V0['ticket_forecasts']+=1
        elif ev=='commit':
            assert key not in preq;preq[key]=e
        elif ev=='path':
            tr=e['tr'];z=e['z'];c=e['early'];n=len(tr);assert mask(tr)==z and 0<n<=14 and all(a['at']['t']==j for j,a in enumerate(tr))
            cost.update(episodes=1,steps=n);S['cost/'+ph].update(episodes=1,steps=n)
            for arm in e['charge']:bill[arm].update(episodes=1,steps=n)
            tset[ph].add(r);pcommit=preq.pop(key,None);assert (pcommit is None)==(c is None)
            if c:
                t=c['t'];assert pcommit['c']==c and c['x']==input_at(tr,t) and tr[t]['at']['action']==c['b']!=c['a'] and e['pre'][-1]==[t,c['a']]
                if pcommit['p'] is not None:
                    scores_same(brain.ask(e['net'],c),pcommit['p']);V0['chosen_forecasts']+=1
            assert not(c and e['alarm']);oa=e['old_act']
            if oa:assert not c and tr[oa['t']]['at']['action']==oa['b']
            row=dict(z=z,c=c,net=e['net'],trace=dig(tr),alarm=e['alarm'],route=e['old_route'])
            if c:row.update(prefix=dig(tr[:c['t']]),at=tr[c['t']]['at']['x'])
            if role=='base' and ph in ('practice','held'):
                ss=[]
                for t,a in e['pre']:
                    s=dict(t=t,x=input_at(tr,t),a=a);assert tr[t]['at']['action']==a and (s['x'][8] or s['x'][9]);ss.append(s)
                    if ph=='held':assert older.get(prior,s)['adv']<=0;V0['checked_early_sites']+=1
                assert not e['alarm'] or all(s['t']<e['alarm'][0][0] for s in ss)
                if ph=='held' and e['alarm']:
                    for t,a,b,g in e['alarm']:
                        s=dict(t=t,a=a,x=input_at(tr,t));p=older.get(prior,s);assert p['adv']>0 and (p['b'],p['g'])==(b,g)
                    t,a,_,_=e['alarm'][0];st=dict(t=t,a=a,x=input_at(tr,t));op=older.get(prior,st)
                    route=0 if installed=='N' else keep.get(installed,dict(**st,p=op),brain.mu,brain.sd)['route']
                    assert e['old_route']==route and (oa is not None)==(route<len(e['alarm']));V0['checked_old_alarms']+=1
                row.update(sites=ss,before={s['t']:dig(tr[:s['t']]) for s in ss},through={s['t']:dig(tr[:s['t']+1]) for s in ss});base[ph,r]=row
            if ph=='practice' and role!='base':
                arm,typ=role.split('_');te=ticket[ph,r,arm];q=te['ticket'];t=q['t'];bl=base[ph,r]
                assert e['tk']['t']==t
                if typ=='wait':
                    assert dig(tr[:t+1])==bl['through'][t] and (not c or c['t']>t) and e['net']==te['net']
                else:assert c and c['b']==q[typ] and c['t']==t and row['prefix']==bl['before'][t] and c['x']==q['x']
                assert (r,role) not in paths;paths[r,role]=z
            elif ph=='ordinary':
                assert r not in ordroots;ordroots.add(r);V0['factual_roots_with_pre']+=bool(e['pre'])
            elif ph=='whole':
                if role=='base':wcur={'r':r,'z':z}
                else:
                    k,part=role.split('_');assert wcur['r']==r
                    if part=='inc':assert e['net']==lives[k];wcur[k]=z
                    else:
                        assert e['net']==k[0]+str(len(fits));b=ballots[k];b['base']+=rel(wcur[k],wcur['z']);b['draft']+=rel(wcur[k],z)
            elif ph=='held':
                assert frozen and not sealed and role not in held[r];held[r][role]=row
                if role in frozen:assert frozen[role]==e['net']
                if c:
                    k=(r,c['t'],c['b']);assert k not in obs or obs[k][:2]==(z,row['trace'])
                    obs.setdefault(k,(z,row['trace'],role))
            elif ph=='diagnostic':
                assert sealed and c and role=='fork';k=(r,c['t'],c['b']);assert k not in obs and k not in fork and row['prefix']==base['held',r]['before'][c['t']]
                fork[k]=z
        elif ev=='answer':
            arm=e['arm'];q=ticket['practice',r,arm]['ticket'];assert (arm,r) not in closedanswers;closedanswers.add((arm,r))
            z=base['practice',r]['z'];assert e['z']==z and e['ds']==[q['b'],q['challenger'],4] and e['ys']==[paths[r,arm+'_'+a] for a in ('b','challenger','wait')] and e['g']==q['g']
            y0,y1,yw=e['ys'];g=e['g'];c=S['practice/'+arm]
            c.update(tests=1,rescue=category(z,y0,g)==2,harm=category(z,y0,g)==3,challenger_rescues=category(z,y1,g)==2,challenger_only=category(z,y1,g)==2 and category(z,y0,g)!=2,wait_rescues=category(z,yw,g)==2,wait_harms=category(z,yw,g)==3,now_over_wait=utility(z,y0,g)>utility(z,yw,g),wait_over_now=utility(z,y0,g)<utility(z,yw,g))
        elif ev=='fit':
            assert e['bill']==dict(bill) and e['h']==len(fits)+1 and len({b['episodes'] for b in bill.values()})==1
            for k in ('directed','random'):assert e['fit'][k]['roots']==selected['practice',k]
            assert e['fit']['ordinary']['roots']==V0['factual_roots_with_pre'];fits.append(e)
        elif ev=='inherit':
            k=e['arm'];b=ballots.pop(k);assert b==e['counts'] and e['old']==lives[k] and e['draft']==k[0]+str(len(fits))
            win=max(('inc','base','draft'),key=b.get);assert e['winner']==win
            lives[k]=dict(inc=lives[k],base='B',draft=e['draft'])[win];assert e['served']==lives[k];wins.append(e);S['inherit/'+k][win]+=1
        elif ev=='freeze':
            assert len(fits)==32 and not preq and not ballots and e['bill']==dict(bill);frozen=e['pol'];assert all(frozen[k]==lives[k] for k in AA)
        elif ev=='seal':
            assert frozen and not sealed and len(held)==e['n']==480 and all(set(recs)==set(frozen)|{'base','matched','shuffled'} for recs in held.values()) and e['used']==len(obs)
            sealed=True
        elif ev=='field':
            assert sealed;t=e['t'];a=e['a'];tab={int(k):v for k,v in e['table'].items()};assert set(tab)==set(range(4))-{a} and t not in fields[r]
            for b,(y,tag) in tab.items():
                k=(r,t,b)
                if tag=='fork':assert k not in obs and fork[k]==y
                else:assert (obs[k][0],obs[k][2])==(y,tag)
            fields[r][t]={b:v[0] for b,v in tab.items()}
        elif ev=='end':assert e['cost']==dict(cost) and e['bill']==dict(bill) and sealed
    assert not preq and len(tset['practice'])==4608 and len(tset['whole'])==576 and len(held)==480 and len(wins)==24
    ks=('practice','ordinary','whole','held');assert all(tset[a].isdisjoint(tset[b]) for a in ks for b in ks if a!=b)
    assert len(closedanswers)==2*selected['practice','directed']==2*selected['practice','random'] and len(ordroots)==4608+3*selected['practice','directed']
    # Reconstruct online budgets, search and both random allocations from the frozen weights and actual waiting prefixes.
    rqd,rrand,rchall,ryoke=[Random(sd+j) for j in (11,12,13,15)]
    for st in range(0,len(ticks),14):
        hh,e0=ticks[st];ph=e0['ph'];train=ph=='practice';tags=('directed','random') if train else ('matched','shuffled')
        offset=C['banks']['train' if train else 'held'][0];start=((e0['batch']-offset)%C['stride'])*3
        rr=[offset+(j%3)*C['stride']+j//3 for j in range(start,start+48)]
        used=set();rnd=set();who='d'+str(hh) if train else frozen['directed'];oname='r'+str(hh) if train else who
        for t,(_h,e) in enumerate(ticks[st:st+14]):
            assert _h==hh and e['t']==t and e['batch']==rr[0]
            avail={r:s for r in rr for s in base[ph,r]['sites'] if s['t']==t}
            left=[r for r in avail if r not in used];right=[r for r in avail if r not in rnd]
            assert list(avail)==e['avail'] and e['left']==left and e['right']==right
            pr={r:brain.ask(who,avail[r]) for r in left} if who!='B' else {}
            if train:
                want=[r for r in left if rqd.random()<pr[r]['rescue']+pr[r]['harm']];want.sort(key=lambda r:-pr[r]['rescue'])
                n=min(len(want),len(right),12-len(used));rand=rrand
            else:
                want=[r for r in left if r in pr and pr[r]['adv']>0];n=min(len(want),len(right));rand=ryoke
            assert want==e['demand'] and e['chosen']==want[:n] and rand.sample(right,n)==e['random']
            S['allocation/'+ph].update(demand=len(want),granted=n,not_granted=len(want)-n)
            for tag,accepted,name0 in ((tags[0],want[:n],who),(tags[1],e['random'],oname)):
                for r in accepted:
                    q=ticket[ph,r,tag]['ticket'];s=avail[r];p=brain.ask(name0,s);assert q['x']==s['x'] and q['a']==s['a'] and (q['b'],q['g'])==(p['b'],p['g'])
                    if train:assert q['challenger']==rchall.choice([j for j in range(4) if j not in (s['a'],p['b'])])
            used.update(want[:n]);rnd.update(e['random'])
        if not train:
            for tag,ids in ((tags[0],used),(tags[1],rnd)):
                for r in rr:assert bool(held[r][tag]['c'])==(r in ids)
    # Compare the same fresh tasks; denominators include tasks without a signal/earlier opportunity.
    for r,allr in held.items():
        bl=base['held',r];z=bl['z'];ss=bl['sites'];mm=fields[r];assert {s['t'] for s in ss}==set(mm)
        t0=bl['alarm'][0][0] if bl['alarm'] else None;g0=bl['alarm'][0][3] if bl['alarm'] else None;region='old_alarm' if t0 is not None else 'no_old_alarm'
        possible=any(rel(z,y)>0 for s in ss for y in mm[s['t']].values())
        per={s['t']:any(rel(z,y)>0 for y in mm[s['t']].values()) for s in ss}
        for label in ('scope/all','scope/'+region):
            S[label].update(n=1,has_site=bool(ss),sites=len(ss),can_gain=possible,can_save_old_g=bool(g0 and any(category(z,y,g0)==2 for s in ss for y in mm[s['t']].values())))
        # Supplemental fixed-question assessment. No new environment trajectory or policy adoption:
        # until the first early move the root is exactly B, then every tested literal has a physical endpoint.
        cold=None;cold_y=z
        for version in ('d0','d16','d32','r32'):
            sq=Counter()
            for s in ss:
                t=s['t'];pg,ph=brain.ask(version,s,full=True)
                if version=='d0' and cold is None:
                    cp=brain.ask(version,s)
                    if cp['adv']>0:cold=cp;cold_y=mm[t][cp['b']]
                for b,y in mm[t].items():
                    for j,g in enumerate((1,2)):
                        if not s['x'][8+j]:continue
                        sq['q']+=1;safe=category(z,y,g)==2;harm=bool(z&~y)
                        sq['safe_error']+=(float(pg[j,b])-safe)**2;sq['harm_error']+=(float(ph[b])-harm)**2
                        sq['safe_pred']+=float(pg[j,b]);sq['safe_actual']+=safe;sq['harm_pred']+=float(ph[b]);sq['harm_actual']+=harm
            if sq:
                dest=S['fixed_questions/'+version];dest['roots']+=1;dest['queries']+=sq['q']
                for met,val in sq.items():
                    if met!='q':dest[met+'_root_sum']+=val/sq['q']
        a=S['replay/cold'];cmp(a,z,cold_y);a.update(early=cold is not None,rescue=bool(cold and category(z,cold_y,cold['g'])==2),harm=bool(z&~cold_y),both=cold_y==3,timely=bool(cold_y&1),intact=bool(cold_y&2))
        cmp(S['pair/cold_replay->directed_raw'],cold_y,allr['directed_raw']['z'])
        for role,row in allr.items():
            y=row['z'];c=row['c'];gs=c['g'] if c else 0;cy=category(z,y,gs) if c else 0;nm0=row['net']
            if c:
                t,b=c['t'],c['b'];assert t in mm and mm[t][b]==y and row['prefix']==bl['before'][t] and row['trace']==obs[r,t,b][1]
            else:assert row['trace']==bl['trace']
            for lab in ('arm/'+role,'by/'+region+'/'+role):
                a=S[lab];cmp(a,z,y);a.update(early=bool(c),rescue=cy==2,harm=bool(z&~y),both=y==3,timely=bool(y&1),intact=bool(y&2),same_named_old_rescue=bool(c and g0==gs and cy==2),saved_old_g=bool(c and g0 and category(z,y,g0)==2))
                if c:
                    a['early_on_recoverable_root']+=possible;a['at_recoverable_site']+=per[t];a['original_keeps_named']+=bool(z&gs)
                    if t0 is not None:a['lead_sum']+=t0-t
            if role in frozen:
                preds=[brain.ask(nm0,s) for s in ss] if nm0!='B' else [];pos=[j for j,p in enumerate(preds) if p['adv']>0]
                ai=pos[0] if pos else None;assert bool(c)==(ai is not None)
                if c:
                    p=preds[ai];assert c['t']==ss[ai]['t'] and (gs,b)==(p['g'],p['b'])
                    w=mm[ss[pos[1]]['t']][preds[pos[1]]['b']] if len(pos)>1 else z
                    a=S['judgment/'+role];a.update(n=1,rescue_pred=p['rescue'],harm_pred=p['harm'],rescue_events=cy==2,harm_events=cy==3,
                         rescue_sq=(p['rescue']-(cy==2))**2,harm_sq=(p['harm']-(cy==3))**2,wait_pred=p['wait'],wait_actual=utility(z,w,gs),
                         now_better=utility(z,y,gs)>utility(z,w,gs),wait_better=utility(z,y,gs)<utility(z,w,gs))
                    kind='rescue' if cy==2 else 'harm' if cy==3 else 'same'
                    if role=='directed' and kind not in examples and kind!='same':
                        examples[kind]=dict(i=i,r=r,t=c['t'],b=c['b'],g=gs,nominal=c['a'],old_t=t0,old_g=g0,B=z,early=y,real_defer=w,forecast=p)
                if preds and possible:
                    anygood=any(category(z,mm[s['t']][p['b']],p['g'])==2 for s,p in zip(ss,preds));a=S['coverage/'+role]
                    a.update(potential=1,has_own_right_pair=anygood,no_right_pair=not anygood,miss_timing=anygood and cy!=2,miss_abstained=anygood and not c,rescue=cy==2)
                elif nm0=='B' and possible:S['coverage/'+role]['inactive_possible']+=1
        for aa,bb in [('base','directed'),('random','directed'),('ordinary','directed'),('shuffled','matched'),('half','directed'),('half_raw','directed_raw'),('directed_raw','directed')]:
            cmp(S['pair/'+aa+'->'+bb],allr[aa]['z'],allr[bb]['z'])
    for k,b in bill.items():S['bill/'+k].update(b)
    V0.update(paths=cost['episodes'],steps=cost['steps'],events=num+1,training_roots=len(tset['practice']),ordinary_roots=len(ordroots),whole_roots=len(tset['whole']),held=len(held),new_held_forks=len(fork),reused_held_choices=len(obs),all_held_alternatives=len(obs)+len(fork),weights=len(weights),optimizer_steps_each=sum(e['fit']['directed']['n'] for e in fits))
    assert V0['all_held_alternatives']==S['scope/all']['sites']*3
    return dict(i=i,world=origin['world'],original=origin['original'],parameters=origin['parameters'],installed=frozen,stats=S,examples=examples)
def main():
    start=read(R/'start.json');end=read(R/'exit.json');assert end['complete'] and end['done']==C['sources']
    for f,h in start['pins'].items():assert hashlib.sha256((E.parents[2]/f).read_bytes()).hexdigest()==h
    ss=[]
    for i in C['sources']:
        ss.append(source(i));print('read',i,flush=True)
    total=defaultdict(Counter)
    for s in ss:
        for k,c in s['stats'].items():total[k].update(c)
    assert (total['verified']['paths'],total['verified']['steps'])==(end['cost']['episodes'],end['cost']['steps'])
    write(E/'results.json',dict(native=end,pooled=total,sources=ss))
    keys=['n','early','rescue','harm','gain','loss','trade','same','both','timely','intact','at_recoverable_site','original_keeps_named','same_named_old_rescue']
    with (E/'comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        out=csv.writer(f);out.writerow(['method',*keys]);out.writerows([[k[4:],*(c[x] for x in keys)] for k,c in total.items() if k.startswith('arm/')])
    with (E/'source_comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        out=csv.writer(f);out.writerow(['source','world','installed','method','n','early','rescues','harms','both'])
        for s in ss:
            for k in (*AA,'matched','shuffled','base'):
                c=s['stats']['arm/'+k];out.writerow([s['i'],s['world'],s['installed'].get(k),k,c['n'],c['early'],c['rescue'],c['harm'],c['both']])
    print(dict(total['verified']),flush=True)
if __name__=='__main__':main()
