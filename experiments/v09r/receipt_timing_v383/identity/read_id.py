"""Reconstruct the two identity corrections, issued commands, independent admission and full actually executed trajectories. No simulator."""
from pathlib import Path
import sys,os,json,gzip,argparse
for nm in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[nm]='1'
E=Path(__file__).resolve().parent;D3=E.parent;sys.path.insert(0,str(D3));sys.path.insert(0,str(D3.parent/'paid_question_v382'))
from learn383 import Timing,context,value
from policy382 import FeedbackInquiry
from policy_id import CorrectedTiming
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
roles=('original','mask','refit');js=lambda p:json.loads(p.read_bytes())
def nz(p):
    with np.load(p) as f:return dict(f)
def dump(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
def eq(a,b):assert np.array_equal(a,b)
def near(a,b):assert np.allclose(a,b,rtol=2e-7,atol=2e-7)
def flow(a):return dict(good=int((a>0).sum()),bad=int((a<0).sum()),net=int(a.sum()),n=len(a))
def check(arg):
    root,i=arg;cfg=js(root/'start.json')['cfg'];old=D3/('run1' if root.name=='run1' else 'wire1');w=root/str(i);ot=old/str(i);ad=js(w/'adopt.json');pa=js(ot/'adopt.json');wf=nz(ot/'frozen383.npz');fit=nz(w/'fits.npz');models={};pol={};cc=defaultdict(Counter);pp=defaultdict(Counter);examples={};seen=set()
    for k in 'UT':
        t=k+'_';m=Timing(wf[t+'wn'].shape[0],cfg);models[k]=m
        for a in m.snapshot():setattr(m,a,wf[t+a])
        pol[k]=FeedbackInquiry(D3.parent/'paid_question_v382'/'run1',i,k,'active');d=m.wg.shape[0];H=np.eye(d)*cfg['option_reg'];yz=np.zeros(d);n=e=0
        for j in range(js(old/'train_end.json')['waves']):
            ff=ot/f'{j:03}_practice'
            with np.load(ff/'t2_before_execution.npz') as p,np.load(ff/'before_read.npz') as h,np.load(ff/'terminal.npz') as z:
                sel=h['sel'];acts=p[t+'now'][sel];y=z[t+'y'][sel,acts];eq(y,z[t+'prospective_option_test'][:,0]);eq(y[acts==0],np.zeros((acts==0).sum()));ix=sel[acts!=0];x=p[t+'gx'][ix];target=y[acts!=0]-p[t+'prior'][ix,0];H+=x.T@x;yz+=x.T@target;n+=len(acts);e+=len(ix)
        near(np.linalg.solve(H,yz),fit[t+'B']);eq([n,e],fit[t+'counts']);cc[t+'train'].update(tickets=n,nonempty=e,known_zero=n-e)
    actors={(k,v,ca):CorrectedTiming(root,old,i,k,v,candidate=ca) for k in 'UT' for v in roles for ca in (True,False)}
    for ph,num in [('trial',1),('blind',cfg['blind_panels'])]:
        for j in range(num):
            f=w/f'{j}_{ph}';before=nz(f/'before.npz');p=nz(f/'before_new_read.npz');early=nz(f/'early.npz');t2=nz(f/'choose_before_t2_step.npz');q=nz(f/'after_actual_t2.npz');z=nz(f/'terminal.npz');tail=nz(f/'tail.npz')['root_z_steps'];done=js(f/'done.json');pc=done['physical'];pp[ph].update(pc);g=before['goal'];n=len(g);ii=np.arange(n)
            roots=set(before['root'])|set(tail[:,0]);assert len(roots)==pc['opened']==cfg['phases'][ph] and not seen&roots;seen.update(roots)
            paths={}
            with gzip.open(f/'routes.jsonl.gz','rt',encoding='utf8') as out:
                for row in out:
                    h,e,u,v,zz,tr=json.loads(row);ky=h,e,u,v;assert ky not in paths and tr[1][0]+[tr[1][1]]==before['arr'][h].tolist();paths[ky]=zz,tr,[r[2] for r in tr]
            assert len(paths)==pc['routes'] and sum(len(p[2]) for p in paths.values())==pc['route_steps'] and pc['steps']==pc['prefix']+pc['route_steps']+int(tail[:,2].sum());used=set()
            for k in 'UT':
                t=k+'_';m=models[k];oldp=pol[k];core=p[t+'core'];pen=oldp.propose(core,g,before[t+'loc_q'],p['order'],p['rand'],p['fake']);eq(pen.ask,p[t+'ask']);eq(early[t+'paid']>=3,pen.ask);pl=oldp.commit(pen,early[t+'paid'][pen.ask]);eq(pl['early_offer'],early[t+'e']);eq(pl['command'],early[t+'cmd'])
                ob=t2[t+'obs'];lc=t2[t+'local'];a=oldp.respond(pl,ob,t2[t+'nat'],lc);base=np.where(a==0,ob[:,9],a-1);eq(base,t2[t+'base']);e1=early[t+'e'];x=context(core,g,e1,pl['command'],base,ob,lc);near(x,t2[t+'x']);b=m.begin(x,base);eq(b['now'],t2[t+'now']);near(b['gx'],t2[t+'gfeat']);waitv=b['used'][:,1];near(waitv,t2[t+'wait_value']);I=b['now']!=0;adv=dict(original=b['used'][:,0],mask=np.where(I,b['used'][:,0],0),refit=np.where(I,b['prior'][:,0]+b['gx']@fit[t+'B'],0))
                when={r:np.argmax(np.c_[np.zeros(n),v,waitv],1) for r,v in adv.items()}
                for r in roles:near(adv[r],t2[t+r+'_now_value']);eq(when[r],t2[t+r+'_when'])
                eq(when['original'],b['when']);li=ii[np.logical_or.reduce([w0==2 for w0 in when.values()])];eq(li,q[t+'wait_rows']);live=q[t+'live'];ob3=q[t+'reached'];act=q[t+'executed'];r3=np.zeros(n,int)
                if len(li):
                    small={a:v[li] for a,v in b.items()};r3[li]=m.arrived(x[li],small,ob3,live,act)['receipt'];eq(r3[li],q[t+'receipt_cmd'])
                scores={};traces={};raw={}
                for r in ('keep',*roles):
                    ww=when.get(r,np.zeros(n,int));now=b['now'];req2=np.where((ww==1)&I,now-1,base);req3=np.where((ww==2)&(r3>0),r3-1,-1);eq(req2,q[t+r+'_req2']);eq(req3,q[t+r+'_req3']);obs=[];sr=[]
                    for l in ii:
                        ky=(l,int(e1[l]),int(req2[l]),int(req3[l]));used.add(ky);zz,tr,ops=paths[ky];assert tr[2][0]+[tr[2][1]]==ob[l].tolist();obs.append(zz);sr.append(ops)
                    raw[r]=np.array(obs);eq(raw[r],z[t+r+'_z']);scores[r]=value(raw['keep'],raw[r],g);eq(scores[r],z[t+r+'_y']);traces[r]=sr
                for j0,l in enumerate(li):
                    ky=(l,int(e1[l]),int(base[l]),-1);_,tr,seq=paths[ky];assert act[j0]==seq[2] and bool(live[j0])==(len(seq)>3)
                    if live[j0]:eq(ob3[j0],tr[3][0]+[tr[3][1]])
                oldscore=scores['original'] if pa[t+'timing'] else scores['keep'];eq(oldscore,z[t+'incumbent_y'])
                for r in roles:
                    delta=scores[r]-oldscore;cc[t+ph+'_'+r].update(flow(delta));assert int(delta.sum())==done['scores'][k][r]
                    if ph=='trial':assert ad[t+r]==(delta.sum()>0);continue
                    applied=delta if ad[t+r] else delta*0;eq(applied,z[t+r+'_used_delta']);cc[t+'retained_'+r].update(flow(applied));before_op=when['original'];after_op=when[r];diff=scores[r]-scores['original'];oo=cc[t+'vs_original_'+r];oo.update(flow(diff));oo.update(timing_shift=int((before_op!=after_op).sum()),path_changed=sum(a!=b0 for a,b0 in zip(traces[r],traces['original'])),empty_chosen=int(((after_op==1)&~I).sum()),entered_wait_from_empty=int(((before_op==1)&~I&(after_op==2)).sum()))
                    for ca in (True,False):
                        actor=actors[k,r,ca];dec=actor.decide(x,base);wa=dec['wait'];p0=np.searchsorted(li,wa);eq(li[p0],wa);nextreq=actor.after(dec,live[p0],public_t3=ob3[p0],actual_t2=act[p0])
                        which=r if ca or ad[t+r] else ('original' if pa[t+'timing'] else 'keep');eq(np.where(dec['now_request']>=0,dec['now_request'],base),q[t+which+'_req2']);after=np.full(n,-1,int);after[wa]=nextreq;eq(after,q[t+which+'_req3'])
                    for good,sg in [('better',1),('worse',-1)]:
                        ix=np.flatnonzero(diff*sg>0);key=t+r+'_'+good
                        if len(ix) and key not in examples:
                            h0=int(ix[0]);examples[key]=dict(root=int(before['root'][h0]),goal=int(g[h0]),source=i,empty_now=not bool(I[h0]),original_now=float(adv['original'][h0]),corrected_now=float(adv[r][h0]),wait=float(waitv[h0]),original_when=int(when['original'][h0]),corrected_when=int(when[r][h0]),z_keep=int(raw['keep'][h0]),z_original=int(raw['original'][h0]),z_corrected=int(raw[r][h0]),orig_path=traces['original'][h0],new_path=traces[r][h0])
            assert used==set(paths)
    return dict(source=i,roots=len(seen),counts=cc,physical=pp,accepted=ad,examples=examples)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='run1');a=p.parse_args();root=E/a.root;cfg=js(root/'start.json')['cfg'];run=js(root/'exit.json');assert run['complete'];out=root/'report';out.mkdir();cc=defaultdict(Counter);pp=defaultdict(Counter);ac=Counter();nn=0
    with ProcessPoolExecutor(max_workers=min(5,len(cfg['sources']))) as pool:
        for s in pool.map(check,[(root,i) for i in cfg['sources']]):
            dump(out/(str(s['source'])+'.json'),s);nn+=s['roots'];ac.update(s['accepted'])
            for k,v in s['counts'].items():cc[k].update(v)
            for k,v in s['physical'].items():pp[k].update(v)
    for k,v in pp.items():assert v==Counter(run['physical'][k])
    dump(out/'summary.json',dict(complete=True,verified_roots=nn,counts=cc,physical=pp,accepted=ac));print('actual branch replay checked',nn)
if __name__=='__main__':main()
