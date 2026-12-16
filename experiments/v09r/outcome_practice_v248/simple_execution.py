"""Three previously unexecuted policies for the unchanged 126-weight value net."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip,hashlib,json,sys,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WINDOWS={'first32':(0,32),'middle32':(32,64),'post_early32':(64,96),'last32':(96,128),'all':(0,128)}

def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def worker(ti,task,seed,c,output):
    import torch
    from program import OutcomeMemory,load_net,previous,weight_hash
    torch.set_num_threads(1)
    tasks=previous.load_module('v248_mean_worlds',HERE.parent/'transfer_credit_program_v238/tasks.py')
    folder=Path(output)/f'{task}_{seed}';folder.mkdir();runs=[]
    for variant in c['variants']:
        net=load_net(HERE/'run1/outcome_net.pt');memory=OutcomeMemory(net)
        routed=variant=='outcome_practice'
        router=previous.PracticeRouter() if routed else None
        trials=previous.TrialMemory(router) if routed else None
        before={'outcome':weight_hash(net)}
        if routed:before['router']=weight_hash(router)
        world=tasks.World(task,seed,128)
        arng=np.random.default_rng(c['action_rng_base']+seed+1000*ti)
        rrng=np.random.default_rng(c['router_rng_base']+seed+1000*ti)
        vrng=np.random.default_rng(c['outcome_rng_base']+seed+1000*ti)
        episodes=[];events=0;sampling=0;started=time.monotonic()
        with gzip.open(folder/f'{variant}.jsonl.gz','xt',encoding='utf-8',compresslevel=2) as raw:
            for ep in range(128):
                x,goal=world.reset(ep);step=0;done=False
                while not done:
                    post=net(x,goal,memory);start_trial=end_trial=None;selection_draw=None
                    if step==0:
                        if routed:
                            profile=torch.cat((post['mean'].sort().values,torch.as_tensor(goal,dtype=torch.float32)))
                            route=router(profile,trials)
                            samples=rrng.beta(route['alpha'].numpy().astype(float),route['beta'].numpy().astype(float));head=int(np.argmax(samples))
                            start_trial=dict(profile=profile.tolist(),alpha=route['alpha'].tolist(),beta=route['beta'].tolist(),
                                samples=samples.tolist(),head=head,memory_trials=len(trials.rows),profile_kind='actual_value_mean')
                        elif variant=='outcome_mix':
                            selection_draw=float(rrng.random());head=int(selection_draw<.5)
                        else:head=1
                    value_record={k:(v.tolist() if torch.is_tensor(v) else v) for k,v in post.items()}
                    if head==0:
                        samples=vrng.beta(post['alpha'].numpy().astype(float),post['beta'].numpy().astype(float))
                        chosen=int(np.argmax(samples));policy=np.eye(3)[chosen];sampling+=1
                        value_record.update(samples=samples.tolist(),sample_index=sampling-1)
                    else:
                        mean=post['mean'].numpy();policy=(mean==mean.max()).astype(float)
                        value_record.update(samples=None,sample_index=None)
                    policy=policy/policy.sum();draw=float(arng.random());action=int(np.searchsorted(np.cumsum(policy),draw,side='right'))
                    nxt,facts,done,score=world.step(action)
                    event=dict(id=f'{task}/{seed}/{variant}/{ep}/{step}',source=x.tolist(),action=action,
                        feedback=facts.tolist(),next=nxt.tolist(),terminal=bool(done))
                    projection=memory.observe(event)
                    if routed and done:end_trial=trials.observe(f'{task}/{seed}/{variant}/trial/{ep}',profile,head,float(score))
                    events+=1
                    row=dict(episode=ep,step=step,event=event,goal=goal.tolist(),head=head,policy=policy.tolist(),draw=draw,
                        score=score,value_record=value_record,trial_start=start_trial,trial_end=end_trial,
                        mixture_selection=selection_draw,projection=projection,memory_events_after=events,parameter_updates=0)
                    raw.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');x=nxt;step+=1
                episodes.append(dict(episode=ep,success=float(score),head=head,steps=step))
        after={'outcome':weight_hash(net)}
        if routed:after['router']=weight_hash(router)
        assert before==after
        rr=dict(task=task,seed=seed,variant=variant,episodes=episodes,actual_actions=events,sampling_actions=sampling,
            weights_before=before,weights_after=after,parameters=126+(115 if routed else 0),parameter_updates=0,
            actual_router_trials=len(trials.rows) if routed else 0,completed_value_episodes=len(memory.episodes),wall_seconds=time.monotonic()-started)
        for w,(lo,hi) in WINDOWS.items():rr[w]=float(np.mean([e['success'] for e in episodes[lo:hi]]))
        rr['mean_head_fraction']={w:float(np.mean([e['head'] for e in episodes[lo:hi]])) for w,(lo,hi) in WINDOWS.items()}
        write(folder/f'{variant}.json',rr);runs.append(rr)
    return runs

def run():
    c=json.loads((HERE/'mean_use_contract.json').read_text(encoding='utf-8'));out=HERE/c['run_directory'];out.mkdir()
    pins=json.loads((HERE/'run1/inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    for rel in ['mean_use_contract.json','simple_execution.py','MEAN_USE_MATH.md','execution_diagnosis.json','run1/outcome_net.pt']:
        p=HERE/rel;pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    write(out/'inputs.json',pins);runs=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        fs=[pool.submit(worker,ti,t,s,c,str(out)) for ti,t in enumerate(c['tasks']) for s in c['seeds']]
        for i,f in enumerate(as_completed(fs),1):
            runs.extend(f.result())
            if i%16==0:print(f'Completed {i}/{len(fs)}, seconds={time.monotonic()-start:.1f}',flush=True)
    assert sum(len(r['episodes']) for r in runs)==24576 and sum(r['actual_actions'] for r in runs)==30720
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    summary={t:{} for t in c['tasks']}
    for t in c['tasks']:
        for variant in c['variants']:
            rs=[r for r in runs if r['task']==t and r['variant']==variant]
            z={w:float(np.mean([r[w] for r in rs])) for w in (*WINDOWS,'wall_seconds')}
            z['per_seed']={str(r['seed']):{w:r[w] for w in WINDOWS} for r in rs}
            z['mean_head_fraction']={w:float(np.mean([r['mean_head_fraction'][w] for r in rs])) for w in WINDOWS}
            summary[t][variant]=z
    result=dict(summary=summary,runs=len(runs),actual_episodes=sum(len(r['episodes']) for r in runs),actual_actions=sum(r['actual_actions'] for r in runs),
        actual_router_trials=sum(r['actual_router_trials'] for r in runs),completed_value_episodes=sum(r['completed_value_episodes'] for r in runs),
        elapsed_seconds=time.monotonic()-start,inputs_unchanged=True,parameter_updates=0)
    write(out/'result.json',result);print(json.dumps({k:v for k,v in result.items() if k!='summary'}),flush=True)

def review():
    import arithmetic as ar
    c=json.loads((HERE/'mean_use_contract.json').read_text(encoding='utf-8'));out=HERE/c['run_directory']
    pins=json.loads((out/'inputs.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items())
    model=json.loads((HERE/'run1/models.json').read_text(encoding='utf-8'))
    oldrouter=json.loads((HERE.parent/'practice_policy_v247/run1/model.json').read_text(encoding='utf-8'))['router_hash']
    base=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'));res=json.loads((out/'result.json').read_text(encoding='utf-8'))
    records=episodes=trials_total=0;worst=0.
    for ti,t in enumerate(c['tasks']):
        for seed in c['seeds']:
            erng=np.random.default_rng(seed);perm=erng.permutation(3);contexts=erng.choice([-1.,1.],128)
            erng.uniform(-1.,1.,128);nuisance=erng.uniform(-.15,.15,(128,2));noise=erng.random(128)
            for variant in c['variants']:
                folder=out/f'{t}_{seed}';run=json.loads((folder/f'{variant}.json').read_text(encoding='utf-8'))
                expected={'outcome':model['outcome_hash']};routed=variant=='outcome_practice'
                if routed:expected['router']=oldrouter
                assert run['weights_before']==run['weights_after']==expected and run['parameter_updates']==0
                arng=np.random.default_rng(c['action_rng_base']+seed+1000*ti)
                rrng=np.random.default_rng(c['router_rng_base']+seed+1000*ti)
                vrng=np.random.default_rng(c['outcome_rng_base']+seed+1000*ti)
                history=[];pending=[];trials=[];scores=[];head_history=[];ep=step=n=nsamples=0
                with gzip.open(folder/f'{variant}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        row=json.loads(line);e=row['event'];a=e['action'];vp=row['value_record']
                        assert (row['episode'],row['step'],row['memory_events_after'])==(ep,step,n+1)
                        assert e['id']==f'{t}/{seed}/{variant}/{ep}/{step}' and row['goal']==[1.,0.]
                        if step==0:
                            x=np.array([contexts[ep],0.,0.,*nuisance[ep]],np.float32)
                            if t=='nuisance_shift' and ep>=64:x[3]+=2.;x[4]-=2.
                        np.testing.assert_array_equal(e['source'],x)
                        aa,bb,mm=ar.value_posterior(x,row['goal'],history)
                        assert vp['episodes']==ep and vp['rows']==sum(len(h['actions']) for h in history)
                        for got,want in [(vp['alpha'],aa),(vp['beta'],bb),(vp['evidence_mass'],mm),(vp['mean'],aa/(aa+bb))]:
                            worst=max(worst,float(np.max(np.abs(np.array(got)-want))))
                            np.testing.assert_allclose(got,want,atol=2e-5,rtol=1e-6)
                        if step==0:
                            if routed:
                                entry=row['trial_start'];z=np.r_[np.sort(vp['mean']),row['goal']]
                                assert entry['memory_trials']==ep and entry['profile_kind']=='actual_value_mean'
                                np.testing.assert_array_equal(entry['profile'],z)
                                ra,rb=ar.router_posterior(z,trials,2)
                                np.testing.assert_allclose(entry['alpha'],ra,atol=2e-5,rtol=1e-6)
                                np.testing.assert_allclose(entry['beta'],rb,atol=2e-5,rtol=1e-6)
                                sample=rrng.beta(np.array(entry['alpha']),np.array(entry['beta']))
                                np.testing.assert_array_equal(sample,entry['samples']);head=int(np.argmax(sample));assert head==entry['head']
                            elif variant=='outcome_mix':
                                hd=float(rrng.random());head=int(hd<.5);assert row['mixture_selection']==hd and row['trial_start'] is None
                            else:head=1;assert row['trial_start'] is None
                        else:assert row['trial_start'] is None and row['mixture_selection'] is None
                        assert head==row['head']
                        if head==0:
                            sample=vrng.beta(np.array(vp['alpha']),np.array(vp['beta']))
                            np.testing.assert_array_equal(sample,vp['samples']);assert vp['sample_index']==nsamples;nsamples+=1
                            policy=np.eye(3)[int(np.argmax(sample))]
                        else:
                            assert vp['samples'] is None and vp['sample_index'] is None
                            mean=np.array(vp['mean']);policy=(mean==mean.max()).astype(float);policy/=policy.sum()
                        np.testing.assert_allclose(row['policy'],policy,atol=1e-8)
                        draw=float(arng.random());assert row['draw']==draw
                        assert a==int(np.searchsorted(np.cumsum(row['policy']),draw,side='right'))
                        if t=='delayed' and step==0:
                            first=a;x[1]=1.;x[2]=a-1.;facts=[0.,0.];terminal=False
                        else:
                            ci=int(contexts[ep]>0)
                            if t in ('rule_reversal','stochastic_reversal') and ep>=64:ci=(ci+1)%3
                            ok=a==perm[ci]
                            if t=='delayed':ok=first==perm[ci] and a==perm[(ci+2)%3]
                            if t=='stochastic_reversal':ok=noise[ep]<(.8 if ok else .2)
                            facts=[float(ok),float(not ok)];x[1]=step+1;terminal=True
                        np.testing.assert_array_equal(e['next'],x)
                        assert e['feedback']==facts and e['terminal']==terminal and row['score']==facts[0]
                        pending.append(e);n+=1;records+=1
                        if terminal:
                            pr=ar.projection(pending,ep);stored=row['projection']
                            for k in ('episode','event_ids','sources','actions'):assert pr[k]==stored[k]
                            np.testing.assert_allclose(pr['returns'],stored['returns'],atol=1e-7)
                            history.append(pr);pending=[]
                            if routed:
                                end=dict(id=f'{t}/{seed}/{variant}/trial/{ep}',profile=entry['profile'],head=head,outcome=facts[0])
                                assert row['trial_end']==end;trials.append(end);trials_total+=1
                            else:assert row['trial_end'] is None
                            scores.append(facts[0]);head_history.append(head);ep+=1;step=0;episodes+=1
                        else:assert row['projection'] is None and row['trial_end'] is None;step+=1
                assert ep==128 and n==run['actual_actions'] and nsamples==run['sampling_actions'] and len(trials)==run['actual_router_trials']
                for w,(lo,hi) in WINDOWS.items():
                    assert float(np.mean(scores[lo:hi]))==run[w]==res['summary'][t][variant]['per_seed'][str(seed)][w]
                    assert float(np.mean(head_history[lo:hi]))==run['mean_head_fraction'][w]
        print('Checked '+t,flush=True)
    assert (episodes,records,trials_total)==(24576,30720,8192)
    comparisons={}
    pairs=[('outcome_practice','outcome_mean'),('outcome_practice','outcome_mix'),('outcome_mean','outcome_only'),('outcome_mean','v247_practice'),('outcome_practice','v247_practice'),('outcome_practice','v235_soft')]
    for t in c['tasks']:
        merged={**base['summary'][t],**res['summary'][t]};comparisons[t]={}
        for l,r in pairs:
            comparisons[t][l+'-'+r]={}
            for w in WINDOWS:
                ds=[merged[l]['per_seed'][str(s)][w]-merged[r]['per_seed'][str(s)][w] for s in c['seeds']]
                comparisons[t][l+'-'+r][w]=dict(percentage_points=100*float(np.mean(ds)),per_seed=dict(zip(map(str,c['seeds']),ds)),positive=sum(d>0 for d in ds),ties=sum(d==0 for d in ds),negative=sum(d<0 for d in ds))
    report=dict(status='new_mean_use_actual_trajectories_value_math_and_execution_match',episodes=episodes,records=records,router_trials=trials_total,
        max_value_difference=worst,comparisons=comparisons,inputs_unchanged=len(pins),new_environment_calls=0,parameter_updates=0,
        limit='Post-result supplemental mechanism test, same-agent NumPy reconstruction, not independent confirmation. All new value, execution and real world results checked.')
    write(out/'stored_review.json',report);print(json.dumps({k:v for k,v in report.items() if k!='comparisons'},ensure_ascii=False))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='review':review()
    else:run()
