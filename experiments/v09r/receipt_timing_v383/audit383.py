"""Replay frozen/public and chronological feedback decisions from stored data. Trace the actual requests and complete executed action paths.
Does not create any environment or generate another episode."""
from pathlib import Path
import os,sys,json,gzip,argparse
for z0 in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[z0]='1'
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
import numpy as np
E=Path(__file__).resolve().parent;D=E.parent/'paid_question_v382';P1=E.parent/'prospective_sequence_v381';sys.path[:0]=[str(D),str(P1)]
from learn383 import Timing,ROLES,context,value,obsvec
from policy383 import OneEdit
from policy382 import FeedbackInquiry
from read381 import anchor,P7,P8
def js(p):return json.loads(p.read_bytes())
def dump(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
def nz(p):
    with np.load(p) as f:return dict(f)
def eq(x,y):assert np.array_equal(x,y),(np.shape(x),np.shape(y))
def near(x,y):assert np.allclose(x,y,rtol=3e-7,atol=3e-7),np.max(abs(np.asarray(x)-np.asarray(y)))
def flow(a):return Counter(n=len(a),good=int((a>0).sum()),bad=int((a<0).sum()),net=int(a.sum()))
def effective(b,q,name):
    if name=='now':return b['now']
    if name in ('plan','state','receipt'):
        z=b['plan'] if name=='plan' else q[name];return np.where(z==0,0,4+z)
    w=b['structural'] if name=='structural' else b['when'];late=b['plan'] if name=='same_timing_plan' else q['receipt'];return np.where(w==1,b['now'],np.where((w==2)&(late>0),4+late,0))
def first(r,s):
    return next((i for i,(a,b) in enumerate(zip_longest(r,s,fillvalue=-2)) if a!=b),-1)
def check(arg):
    root,i=arg;cfg=js(root/'start.json')['cfg'];run=js(root/'exit.json');w=root/str(i);ad=js(w/'adopt.json');fr=nz(w/'frozen383.npz');seen=set();co=defaultdict(Counter);phy=defaultdict(Counter);examples={};models={}
    src=nz(P7/'run1'/str(i)/'frozen.npz');src.update({a.replace('_live_','_proposal_'):v for a,v in src.items() if '_live_' in a});th=nz(P8/'run1'/str(i)/'frozen.npz');oa=js(P8/'run1'/str(i)/'adopt.json')
    policies={k:FeedbackInquiry(D/'run1',i,k,'active') for k in 'UT'};actor={(k,role,ca):OneEdit(root,i,k,role,candidate=ca) for k in 'UT' for role in ROLES for ca in (False,True)}
    for ph,count in (('practice',run['waves']),('trial',1),('blind',cfg['blind_panels'])):
        trained=ph=='practice';held=ph=='blind'
        if ph=='trial':
            for k,m in models.items():
                for a,v in m.snapshot().items():near(fr[k+'_'+a],v)
        for j in range(count):
            d=w/f'{j:03}_{ph}';p=nz(d/'before.npz');h=nz(d/'before_read.npz');ea=nz(d/'t1_issued.npz');u=nz(d/'t2_before_execution.npz');l=nz(d/'t3_after_receipt.npz');end=nz(d/'terminal.npz');tail=nz(d/'tail.npz')['root_z_steps'];done=js(d/'done.json');pc=done['physical'];g=p['goal'];n=len(g);ii=np.arange(n);sel=h['sel']
            roots=set(p['root'].tolist())|set(tail[:,0].tolist());assert not (seen&roots) and len(roots)==len(tail)+n==pc['opened']==cfg['phases'][ph];seen.update(roots);phy[ph].update(pc)
            rng=np.random.default_rng(np.random.SeedSequence([cfg['lottery'],i,j,list(cfg['phases']).index(ph)]));eq(rng.random(n),p['coin']);eq(rng.permutation(n),h['order']);eq(rng.random(n),h['rand']);eq(rng.random(n),h['fake_u']);eq(sel,np.sort(rng.choice(n,min(n,cfg['tickets']),replace=False)) if trained else np.array([],int))
            eq(pc.get('inherited_reads',0),p['notice_mask'].sum());eq(pc.get('v382_new_reads',0),((h['U_request']|h['T_request'])&~p['notice_mask']).sum())
            routes={};used=set()
            with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as f:
                for line in f:
                    hh,e,u2,u3,z,tr=json.loads(line);ky=(hh,e,u2,u3);assert ky not in routes and tr[1][0]+[tr[1][1]]==p['arr'][hh].tolist() and 3<=len(tr)<=14
                    routes[ky]=(z,tr,[v[2] for v in tr]);assert u3==-1 or (len(tr)>3 and u3!=tr[3][1])
            assert len(routes)==pc['routes'] and sum(len(v[2]) for v in routes.values())==pc['route_steps'] and pc['steps']==pc['route_steps']+pc['discarded_prefix_steps']+int(tail[:,2].sum())
            if held:om=nz(d/'measurement_only_oldmenu.npz')
            for k in 'UT':
                t=k+'_';core=h[t+'core'];pol=policies[k];pending=pol.propose(core,g,p[t+'loc_q'],h['order'],h['rand'],h['fake_u']);eq(pending.ask,h[t+'request']);answers=ea[t+'paid'];eq(answers>=3,pending.ask);opl=pol.commit(pending,answers[pending.ask]);e=opl['early_offer'];cmd=opl['command'];eq(e,ea[t+'early']);eq(cmd,ea[t+'cmd']);obs=u[t+'ob'];nom=obs[:,9];nat0=u[t+'natural'];lc=u[t+'local'];base=u[t+'base_submit']
                for flip in (0,1):
                    ls=ii[(cmd==2)==bool(flip)]
                    if len(ls):
                        nn,ll=anchor(core[ls],obs[ls],g[ls],src,th,oa,k,flip);eq(nn,nat0[ls]);assert np.allclose(ll,lc[ls],rtol=2e-5,atol=2e-5)
                resp=pol.respond(opl,obs,nat0,lc);eq(base,np.where(resp==0,nom,resp-1));x=context(core,g,e,cmd,base,obs,lc);near(x,u[t+'x'])
                if k not in models:models[k]=Timing(x.shape[1],cfg)
                model=models[k];b=model.begin(x,base)
                for a,v in b.items():near(v,u[t+a])
                got=l[t+'actual_receipt'];alive=l[t+'live'];obs3=l[t+'reached'];q=model.arrived(x,b,obs3,alive,got)
                for a,v in q.items():near(v,l[t+a])
                aa={a:effective(b,q,a) for a in ROLES};ne=np.zeros((n,9),bool);ne[:,0]=True
                for a,c in aa.items():eq(c,l[t+a+'_cmd']);ne[ii,c]=True
                if trained:ne[sel]=True
                if held:ne[:]=True
                eq(ne,l[t+'required']);y=end[t+'y'];z=end[t+'z'];steps=end[t+'steps'];paths={}
                for hh,c in zip(*np.where(ne)):
                    k2=int(c-1) if 1<=c<=4 else int(base[hh]);k3=int(c-5) if c>=5 and alive[hh] and c-5!=obs3[hh,9] else -1
                    ky=(hh,int(e[hh]),k2,k3);used.add(ky);zz,tr,act=routes[ky];paths[hh,c]=act;assert zz==z[hh,c] and len(tr)==steps[hh,c] and tr[2][0]+[tr[2][1]]==obs[hh].tolist()
                    if k2==base[hh]:
                        assert act[2]==got[hh] and bool(alive[hh])==(len(tr)>3)
                        if alive[hh]:assert tr[3][0]+[tr[3][1]]==obs3[hh].tolist()
                eq(y,np.where(ne,value(z[:,0,None],z,g[:,None]),-9));eq(z>=0,ne)
                if trained:
                    util=model.add(x,b,q,got,sel,y[sel,1:5],y[sel,5:9]);near(util,end[t+'prospective_option_test']);eq(util[:,0],y[sel,b['now'][sel]]);eq(util[:,1],y[sel,aa['receipt'][sel]])
                    bill=sum(len({(int(c-1) if 1<=c<=4 else int(base[hh]),int(c-5) if c>=5 and alive[hh] and c-5!=obs3[hh,9] else -1) for c in range(9)}) for hh in sel)
                    extra_good=extra_bad=extra_steps=0
                    for hh in sel:
                        unique={(int(base[hh]),-1)}
                        for cc in range(1,9):
                            ky=(cc-1 if cc<=4 else int(base[hh]),cc-5 if cc>=5 and alive[hh] and cc-5!=obs3[hh,9] else -1)
                            if ky in unique:continue
                            unique.add(ky);extra_steps+=int(steps[hh,cc]);extra_good+=int(y[hh,cc]>0);extra_bad+=int(y[hh,cc]<0)
                    co[t+'learn'].update(tickets=len(sel),local_distinct_ticket_routes=bill,extra_steps=extra_steps,extra_good=extra_good,extra_bad=extra_bad,ordinary_transitions=n,post_terminal_feedback_flipped_next_timing=int((b['when']!=b['shadow']).sum()),base_request_not_executed=int((base!=got).sum()),receipt_nonzero=int(np.count_nonzero(y[sel,aa['receipt'][sel]])),now_nonzero=int(np.count_nonzero(y[sel,aa['now'][sel]])))
                    continue
                for a,c in aa.items():
                    v=y[ii,c];co[t+ph+'_'+a].update(flow(v));assert done['scores'][k][a]==int(v.sum())
                    if not held:assert ad[t+a]==(v.sum()>0);continue
                    keep=l[t+a+'_retained'];eq(keep,c if ad[t+a] else np.zeros(n,int));co[t+'kept_'+a].update(flow(y[ii,keep]))
                    for pref,chosen in [('blind_',c),('kept_',keep)]:
                        n_diff=sum(first(paths[hh,0],paths[hh,chosen[hh]])>=0 for hh in ii);co[t+pref+a].update(executed_path_changed=int(n_diff),more_route_steps=int((steps[ii,chosen]-steps[:,0]).sum()))
                    for ca,want in [(True,c),(False,keep)]:
                        api=actor[k,a,ca];task=api.decide(x,base);ls=task['wait'];after=api.after(task,alive[ls],public_t3=None if a in ('plan','same_timing_plan') else obs3[ls],actual_t2=got[ls] if a in ('receipt','timing','structural') else None)
                        out=np.where(task['now_request']>=0,task['now_request']+1,0);out[ls]=np.where(after>=0,5+after,0)
                        target=np.where((want>=5)&~alive,0,want);eq(out,target)
                if not held:continue
                oldz=end[t+'old_z'];olds=om[t+'paths'];eq(oldz[ii,cmd],z[:,0])
                for hh in ii:
                    for ci,(e0,b20) in enumerate(olds[hh]):
                        ky=(hh,int(e0),int(b20),-1);used.add(ky);assert routes[ky][0]==oldz[hh,ci]
                oldY=value(z[:,0,None],oldz,g[:,None]);F=(z[:,0]&g)==0;oldcan=oldY.max(1)>0;nowcan=y[:,1:5].max(1)>0;latecan=y[:,5:9].max(1)>0
                stuck=F&~oldcan;thirdonly=stuck&~nowcan&latecan;newnow=stuck&nowcan;newany=stuck&(nowcan|latecan);ss=co[t+'scope'];ss.update(n=n,live=int(alive.sum()),base_fail=int(F.sum()),old_can=int((F&oldcan).sum()),old_stuck=int(stuck.sum()),old_stuck_new_now_can=int(newnow.sum()),old_stuck_new_late_can=int((stuck&latecan).sum()),old_stuck_either=int(newany.sum()),only_third=int(thirdonly.sum()),still_no_rescue=int((stuck&~newany).sum()),base_submit_diff_executed=int((base!=got).sum()),inferred_execution_correct=int((q['prob'].argmax(1)==got).sum()),when_keep=int((b['when']==0).sum()),when_now=int((b['when']==1).sum()),when_wait=int((b['when']==2).sum()),empirical_gate_changed=int((b['when']!=b['structural']).sum()))
                ss.update(now_choice_known_noop=int(((b['when']==1)&(b['now']==0)).sum()),wait_then_no_request=int(((b['when']==2)&(q['receipt']==0)).sum()))
                for a in ROLES:ss[a+'_found_new']=ss.get(a+'_found_new',0)+int((newany&(y[ii,aa[a]]>0)).sum());ss[a+'_found_third']=ss.get(a+'_found_third',0)+int((thirdonly&(y[ii,aa[a]]>0)).sum())
                for name,pred in [('plan',b['p']),('state',q['state_scores']),('receipt',q['receipt_scores'])]:ss[name+'_sqerr']=ss.get(name+'_sqerr',0.)+float(((pred-y[:,5:9])**2).sum())
                for A,C in [('state','plan'),('receipt','state'),('receipt','plan'),('timing','same_timing_plan'),('timing','structural'),('timing','now'),('timing','base')]:
                    u1=aa[A];u0=np.zeros(n,int) if C=='base' else aa[C];dlt=y[ii,u1]-y[ii,u0];oo=co[t+A+'_vs_'+C];oo.update(flow(dlt));oo.update(program_change=int((u0!=u1).sum()))
                    for hh in np.flatnonzero(u0!=u1):
                        dif=first(paths[hh,u0[hh]],paths[hh,u1[hh]])
                        if dif<0:assert z[hh,u1[hh]]==z[hh,u0[hh]]
                        else:assert dif>=2
                        tag='same_execution' if dif<0 else 'first_t2' if dif==2 else 'first_t3' if dif==3 else 'first_later';oo[tag]+=1
                for kind,mask in [('new_late_rescue',thirdonly&(y[ii,aa['timing']]>0)),('missed_late_rescue',thirdonly&(y[ii,aa['timing']]<=0)),('receipt_help',y[ii,aa['receipt']]>y[ii,aa['state']]),('receipt_hurt',y[ii,aa['receipt']]<y[ii,aa['state']])]:
                    ii0=np.flatnonzero(mask);ky=t+kind
                    if len(ii0) and ky not in examples:
                        h0=int(ii0[0]);examples[ky]=dict(source=i,root=int(p['root'][h0]),goal_bit=int(g[h0]),base_t2_submitted=int(base[h0]),executed_t2=int(got[h0]),live=bool(alive[h0]),base_z=int(z[h0,0]),old_z=oldz[h0].tolist(),now_y=y[h0,1:5].tolist(),wait_y=y[h0,5:9].tolist(),t2_now_or_wait=b['used'][h0].tolist(),timing=int(b['when'][h0]),commands={a:int(c[h0]) for a,c in aa.items()},consequences={a:int(y[h0,c[h0]]) for a,c in aa.items()},whole_timing_admitted=ad[t+'timing'])
            assert used==set(routes)
    return dict(source=i,n_roots=len(seen),counts=co,physical=phy,adopt=ad,examples=examples)
def main():
    a=argparse.ArgumentParser();a.add_argument('--root',default='run1');arg=a.parse_args();root=E/arg.root;run=js(root/'exit.json');cfg=js(root/'start.json')['cfg'];assert run['complete'] and (root.name!='run1' or run['train_seconds']>=cfg['seconds']);out=root/'report';out.mkdir()
    co=defaultdict(Counter);phys=defaultdict(Counter);nn=0;accepted=Counter()
    with ProcessPoolExecutor(max_workers=min(5,len(cfg['sources']))) as pool:
        for s in pool.map(check,[(root,i) for i in cfg['sources']]):
            dump(out/(str(s['source'])+'.json'),s);nn+=s['n_roots'];accepted.update(s['adopt'])
            for a,c in s['counts'].items():co[a].update(c)
            for a,c in s['physical'].items():phys[a].update(c)
    for ph in phys:assert Counter(phys[ph])==Counter(run['physical'][ph])
    dump(out/'summary.json',dict(complete=True,verified_roots=nn,seconds=run['train_seconds'],waves=run['waves'],accepted=accepted,counts=co,physical=phys))
    print('checked ordinary, practice, one-time trial and frozen real traces; roots',nn)
if __name__=='__main__':main()
