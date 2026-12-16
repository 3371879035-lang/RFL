"""Independent trace replay of three new physical options, the earlier live choice, and old continuations."""
import sys,gzip,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
E=Path(__file__).resolve().parent;P=E.parent;R=E/'run2'
sys.path.insert(0,str(P.parent/'path_feedback_v337'))
from review337 import events,read,mask,input_at,first,change
def delta(z,y,g):
    if (z&y)!=z:return -1
    return int((y&g)>0 and not z&g)
def run(i):
    history=[];s=Counter();changes=Counter();compar=Counter();by=defaultdict(Counter);seen={};examples={};tried=Counter()
    with np.load(P.parent/'path_feedback_v337/run1/scale.npz') as z:mu,sd=z['center'],z['scale']
    for e in events(R/f'{i}.jsonl.gz'):
        if e['event']=='manifest':
            with gzip.open(E/'run1'/f'{i}.jsonl.gz','rt',encoding='utf8') as ff:original=json.loads(next(ff))['roots']
            manifest=e['roots'];assert e['excluded_first_attempt']==original[0]['root'] and manifest==original[1:]
            lookup={q['root']:q for q in manifest};continue
        if e['event']=='issue':
            q=e['q'];r=q['root'];ref=q['slow'];ear=q['other'];g=q['goal'];t=q['t'];z=q['z']
            assert r in lookup and r not in seen and e['prior_count']==len(history) and mask(ref)==z==mask(ear) and ref[:t]==ear[:t]
            dg=0 if g==1 else 1;assert q['lo']==t+first(ear,t)[0][dg]+1 and q['hi']==t+first(ref,t)[0][dg]
            seen[r]=[q['compared_roles'][q['delayed_index']],hashlib.sha256(json.dumps(ref).encode()).digest(),q['compared_roles'][1-q['delayed_index']],hashlib.sha256(json.dumps(ear).encode()).digest(),q['oldseq']]
            batch={};s['windows']+=1
        if e['event']=='path':
            name=e['role'];assert name==('live','0','1','2')[len(batch)] and q['root']==e['root'];batch[name]=e
            tr=e['trace'];assert mask(tr)==e['Z'];tried.update(episodes=1,steps=len(tr))
            ask=e['ask']
            if ask is None:assert ref==tr
            else:
                at=ask['t'];a=ask['a'];b=ask['b'];assert q['lo']<=at<=q['hi'] and input_at(tr,at)==ask['x']
                assert ref[:at]==tr[:at] and ref[at]['at']['action']==a and tr[at]['at']['action']==b
                if a==b:assert ref==tr
            if name!='2':continue
            hh=batch['live']['ask']
            if hh is None:assert all(v['ask'] is None for v in batch.values());s['closed']+=1;continue
            s['open']+=1;a=hh['a'];b=hh['b'];x=np.tanh((np.asarray(hh['x'])-mu)/sd)
            past=[h for h in history if h[0]==g and h[1]==a];weights=[1/(1+np.mean((h[2]-x)**2)) for h in past]
            vs={u:sum(w*delta(y[a],y[u],g) for (gg,aa,xx,y),w in zip(past,weights))/(1+sum(weights)) for u in range(4)}
            pred=max([a]+[u for u in range(4) if u!=a],key=vs.get)
            assert len(past)==hh['prior_matching'] and all(np.isclose(vs[u],hh['model_scores'][str(u)]) for u in vs) and pred==b
            ys={a:z}
            for j,u in enumerate([u for u in range(4) if u!=a]):
                rec=batch[str(j)];assert rec['ask']['b']==u and all(rec['ask'][k]==hh[k] for k in ('a','x','t'));ys[u]=rec['Z'];change(compar,z,ys[u])
                if b==u:assert rec['trace']==batch['live']['trace']
            y=batch['live']['Z'];change(changes,z,y)
            rescue=[u for u in ys if delta(z,ys[u],g)>0];harm=any((z&ys[u])!=z for u in ys);dv=delta(z,y,g)
            s.update(any_preserving_rescue=int(bool(rescue)),any_harm=int(harm),live_switched=int(b!=a),live_won=int(dv>0),live_harmed=int(dv<0),
                     live_other=int(y!=z and dv==0),live_no_change_goal=int(y==z),matching_past_available=int(bool(past)))
            for k in (('found' if dv>0 else 'missed') if rescue else 'no_rescue',):
                if k not in examples:examples[k]=dict(root=r,source=i,bit=g,window=[q['lo'],q['hi']],legal_tick=hh['t'],ordinary=a,first_choice=b,
                        prior_matched=len(past),baseline=z,live=y,rescuing=rescue,all_results=ys,original_pair=q['compared_roles'])
            by['early' if len(history)<12 else 'later'].update(open=1,possible=int(bool(rescue)),actual=int(dv>0),loss=int(dv<0))
        if e['event']=='learn':
            assert e['root']==r and {int(k):v for k,v in e['ys'].items()}==ys and len(history)+1==e['after']
            history.append((g,a,x,ys))
        if e['event']=='end':assert e['cost']==tried and e['measured']==s
    refs=defaultdict(dict)
    for e in events(P/'run1'/f'{i}.jsonl.gz'):
        r=e.get('root')
        if r not in seen:continue
        if e['event']=='path' and e['phase']=='practice':refs[r][e['arm']]=hashlib.sha256(json.dumps(e['trace']).encode()).digest()
        if e['event']=='answer':assert e['seq']==seen[r][4] and 'context' in e['buyers']
    assert all(refs[r][d[0]]==d[1] and refs[r][d[2]]==d[3] for r,d in seen.items())
    return dict(i=i,counts=tried,measures=s,actual_paired=changes,all_changed_action_trials=compar,by_open_window_number=by,examples=examples)
def main():
    end=read(R/'exit.json');assert end['complete'];ss=[run(i) for i in range(8)];groups={}
    for k in ('counts','measures','actual_paired','all_changed_action_trials'):
        groups[k]=Counter()
        for s in ss:groups[k].update(s[k])
    assert groups['counts']==end['cost'] and groups['measures']==end['measured']
    with (E/'results.json').open('x',encoding='utf8') as f:json.dump(dict(run=end,groups=groups,sources=ss),f,indent=2,allow_nan=False)
    print(groups)
if __name__=='__main__':main()
