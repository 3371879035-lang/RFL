"""Source/chronology held read-back; no new environment run and no fitting on trial or held outcomes."""
import os
for t in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[t]='1'
import numpy as np,json,sys,argparse,copy
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from policy388 import E,P7,PublicPolicy,Anchor,iq,features,Model,D6,start_values
from audit385 import js,pack,save,stats,delta,routes,eq,near
from learner388 import Learner,purchases,paired,validation,empty,key
from channels388 import bank,side,pick,BANK_NAMES
AR=('contrast','uniform');MODS=AR+('present',);ROLES=('contrast','uniform','present','pooled','fixed387','retained387','current');K=('U','T')
def duoval(c,ys,yn,fore,other):
    d=ys-yn;c.update(n=len(d),supports=int((d>0).sum()),refutes=int((d<0).sum()),tie=int((d==0).sum()),net=int(d.sum()),fav_gain=int((ys>0).sum()),fav_harm=int((ys<0).sum()),unfav_gain=int((yn>0).sum()),unfav_harm=int((yn<0).sum()),pred_sum=float(fore.sum()),base_pred_sum=float(other.sum()),err=float(((fore-d)**2).sum()),other_err=float(((other-d)**2).sum()),right=int(((d!=0)&(np.sign(fore)==np.sign(d))).sum()),baseline_right=int(((d!=0)&(np.sign(other)==np.sign(d))).sum()))
def compare(c,y,q,ac,bc):
    diff=y-q;c.update(stats(diff));c.update(changed=int((ac!=bc).sum()),extra=int(((ac>=0)&(bc<0)).sum()),fewer=int(((ac<0)&(bc>=0)).sum()))
def contrasts(p,sel,aa,ids):
    return {(int(ids[sel[i]]),int(ids[sel[j]]),int(aa[i])) for i,j in p}
def check(args):
    r,i=args;root=r/str(i);cfg=js(r/'start.json')['cfg'];fin=js(r/'train_end.json');src=P7/'run1'/str(i);ad=js(root/'adopt.json');ad7=js(src/'adopt.json');f7=pack(src/'frozen387.npz');f6=js(D6/'run1'/str(i)/'frozen386.json');f4=js(iq.D4/'run1'/str(i)/'frozen.json');a4=js(iq.D4/'run1'/str(i)/'adopt.json');archive=pack(E/'archive'/f'{i}.npz')
    md={};anchor={};old={};p4={};stale={};credit=Counter();count=defaultdict(Counter);phys=defaultdict(Counter);sids=set();archiveids=set();panel={};examples={};plans=Counter();exact=defaultdict(list);snaps={};reverse={};apol={}
    for k in K:
        t=k+'_';h={f:archive[t+f] for f in ('x','h','c','a','g','y','id')};archiveids.update(h['id'].tolist());old[k]={b:f6[t+b] for b in ('relative','crossover','retained385')};anchor[k]=Anchor.restore({s:f7[t+'inquire_'+s] for s in Anchor.fields});p4[k]=Model.restore(f4[t+'focus'])
        for ar in MODS:md[k,ar]=Learner(h,'c' if ar=='present' else 'h',cfg)
    def seal(n):
        st=js(root/(n+'388.json'));assert {k+'_'+a:m.pack() for (k,a),m in md.items()}==st
    def genstat(k,ar,prior,m):
        new=m.cards;c=count[k+'_generations_'+ar];c.update(decisions=len(set(prior)|set(new)),created=sum(v not in prior for v in new),gone=sum(v not in new for v in prior))
        for v,rr in new.items():
            if v not in prior:continue
            pr=prior[v];changed=pr['id']!=rr['id'];ev=m.evidence.get(pr['id'],empty());c.update(unchanged=int(not changed),changed=int(changed),changed_field=int(changed and pr['f']!=rr['f']),after_both_sides=int(changed and min(ev['n'])>0),after_refutation=int(changed and ev['neg']>0))
            if changed and ev['neg'] and (k+'_'+ar+'_revision') not in examples:examples[k+'_'+ar+'_revision']=dict(source=i,wave=j+1,domain=v,old=pr,new=rr,past_validation=copy.deepcopy(ev))
    seal('initial')
    for ph,L in [('practice',fin['waves']),('trial',1),('blind',cfg['blind_panels'])]:
        if ph=='trial':
            seal('frozen')
            for k in K:
                u=copy.deepcopy(md[k,'contrast'].pack())
                for rec in u['evidence'].values():rec['n'].reverse();rec['s'].reverse()
                reverse[k]=Learner.restore(u)
                for rr in ROLES:apol[k,rr]=PublicPolicy(r,i,k,rr)
                for size in fin['checkpoints']:snaps[k,size]=Learner.restore(js(root/f'practice_at_{size}s_388.json')[k+'_contrast'])
        for j in range(L):
            q=root/f'{j:03}_{ph}';b=pack(q/'before.npz');er=pack(q/'early.npz');i2=pack(q/'t2_issued.npz');pre=pack(q/'predictions_before_outcomes.npz');out=pack(q/'terminal.npz');tail=pack(q/'tail.npz')['root_z_steps'];issued=js(q/'issued_rules.json');rec=routes(q);done=js(q/'done.json');v=done['physical'];phys[ph].update(v);ids=set(b['root'].tolist()+tail[:,0].tolist());assert len(ids)==v['opened'] and not ids.intersection(sids|archiveids);sids.update(ids);account=set()
            assert len(rec)==v['routes'] and sum(len(t0[1]) for t0 in rec.values())==v['route_steps'] and v['steps']==v['route_steps']+v['prefix']+int(tail[:,2].sum())
            for k in K:
                t=k+'_';req=i2[t+'req2'];early=er[t+'e'];o2=i2[t+'ob2'];o3=pre[t+'ob3'];act2=pre[t+'act'];live=pre[t+'live'];valid=live&~i2[t+'imm'];v0=pre[t+'v383'].copy();elig=np.flatnonzero(valid&(v0<0));xx=features(b['goal'][elig],o2[elig],req[elig],o3[elig],act2[elig]);nom=o3[elig,9];pr=p4[k].predict(xx,nom);oc=pr['choose'] if a4[t+'focus'] else np.full(len(elig),-1,int);v0[elig]=oc;al=(pr['pre'][:,:,2]<=pr['pre'][:,:,0])&(pr['post'][:,:,2]<=pr['post'][:,:,0])&(np.arange(4)!=nom[:,None]);good=(oc<0)&al.any(1);at=elig[good];X=xx[good];allow=al[good];nom=nom[good];ix=np.arange(len(at));g=b['goal'][at];ids=b['root'][at]
                eq(v0,pre[t+'base3']);eq(at,pre[t+'elig']);eq(X,pre[t+'features']);eq(allow,pre[t+'allow']);heads,oo=start_values(old[k],X,allow,pr['mix'][good],cfg['prior_mass']);near(heads,pre[t+'legacy_heads']);pred7=anchor[k].predict(X,heads,allow);bv=pred7['v'];near(bv,pre[t+'bv'])
                trip=[(l,int(e),int(u)) for l,(e,u) in enumerate(zip(early,req))];base=[(*tr,int(a)) for tr,a in zip(trip,v0)];account.update(base);bz=np.array([rec[u][0] for u in base],int);eq(bz,out[t+'base_z']);z0=bz[at];paths=[rec[u][1] for u in base];raw0=[];raw1=[];ex0=[]
                for l,tr in enumerate(paths):
                    assert tr[2][0]+[tr[2][1]]==o2[l].tolist() and tr[2][2]==act2[l] and (len(tr)>3)==live[l]
                    if live[l]:assert tr[3][0]+[tr[3][1]]==o3[l].tolist()
                    raw0.append(tr[0][0]+[tr[0][1]]);raw1.append(tr[1][0]+[tr[1][1]]);ex0.append(tr[0][2])
                raw0,raw1,ex0=map(np.array,(raw0,raw1,ex0));h=bank(raw0[at],raw1[at],ex0[at]);c=bank(o2[at],o3[at],act2[at]);eq(h,pre[t+'early_bank']);eq(c,pre[t+'present_bank']);data=dict(x=X,h=h,c=c,g=g,id=ids);lot=pre['lot'][at];ties=pre['tie'][at];vals={};ch={'fixed387':pred7['choice'],'current':oo['retained385'],'retained387':pred7['choice'] if ad7[t+'inquire'] else oo['retained385']}
                for ar in MODS:
                    assert issued[t+ar]==md[k,ar].cards
                    m=md[k,ar];vals[ar],ch[ar]=m.predict(h,c,g,bv,allow)
                vals['pooled'],ch['pooled']=md[k,'contrast'].predict(h,c,g,bv,allow,True)
                for ar,pred in vals.items():near(pred,pre[t+ar+'_v'])
                for ar,cmd in ch.items():eq(cmd,pre[t+ar+'_candidate'])
                def outcomes(sel,ac):
                    z=[];lens=[];exe=[]
                    for l,a in zip(at[sel],ac):
                        ky=(*trip[l],int(a));account.add(ky);v,tr=rec[ky];assert tr[:3]==paths[l][:3] and tr[3][:2]==paths[l][3][:2]
                        z.append(v);lens.append(len(tr));exe.append(int(tr[3][2]))
                    return np.array(z,int),np.array(lens,int),np.array(exe,int)
                if ph=='practice':
                    for ar in AR:
                        m=md[k,ar];tag=t+ar+'_';budget=credit[k,ar]+cfg['deposit'];assert budget==pre[tag+'credit']
                        sel,ac,why,des=purchases(ar,m,data,allow,lot,ties,budget//cfg['max_route']);duos=paired(m,data,sel,ac,des)
                        for nm,u in [('sel',sel),('a',ac),('reason',why),('design',des),('duos',duos)]:eq(u,pre[tag+nm])
                        zz,cost,ex=outcomes(sel,ac);y=delta(z0[sel],zz,g[sel]);eq(zz,out[tag+'z']);eq(y,out[tag+'y']);eq(cost,out[tag+'steps']);eq(ids[sel],out[tag+'root']);credit[k,ar]=budget-int(cost.sum());assert credit[k,ar]==out[tag+'remaining'] and credit[k,ar]>=0 and allow[sel,ac].all() and len(set(sel.tolist()))==len(sel)
                        u=count[t+'purchases_'+ar];u.update(stats(y))
                        u.update(steps=int(cost.sum()),random=int((why==0).sum()),targeted=int((why==1).sum()),fallback=int((why==2).sum()),exec_changed=int(sum(a!=paths[l][3][2] for a,l in zip(ex,at[sel]))))
                        if ar=='contrast':
                            actual=contrasts(des,sel,ac,ids);other=actual
                            if k in stale:
                                s0,a0,_,dx=purchases(ar,stale[k],data,allow,lot,ties,budget//cfg['max_route']);other=contrasts(dx,s0,a0,ids);x=count[t+'change_question'];x.update(actual=len(actual),changed=len(actual-other),old_only=len(other-actual),same=len(actual&other),waves=1)
                                for p,n0 in des:
                                    if (int(ids[sel[p]]),int(ids[sel[n0]]),int(ac[p])) not in other:x.update(supports=int(y[p]>y[n0]),refutes=int(y[p]<y[n0]),tied=int(y[p]==y[n0]),found_gain=int(max(y[p],y[n0])>0),found_harm=int(min(y[p],y[n0])<0))
                            stale[k]=Learner.restore(copy.deepcopy(m.pack()))
                        checkout=[(ar,m,duos)]
                        if ar=='contrast':
                            pm=md[k,'present'];dy=paired(pm,data,sel,ac);eq(dy,pre[t+'present_duos']);checkout.append(('present',pm,dy))
                        for nm,model,pairs0 in checkout:
                            pred=vals[nm][sel,ac];pool=vals['pooled'][sel,ac] if ar=='contrast' else model.predict(h,c,g,bv,allow,True)[0][sel,ac];zctx=data[model.view]
                            uq=count[t+'online_fit_'+nm];uq.update(n=len(y),squared=float(((pred-y)**2).sum()),pool_squared=float(((pool-y)**2).sum()))
                            for designation,pairs1 in [('all',pairs0)]+([('deliberate',des)] if nm=='contrast' else []):
                                p,n0=pairs1.T;selp=sel[p];seln=sel[n0];assert (g[selp]==g[seln]).all() and (ac[p]==ac[n0]).all() and len(np.unique(pairs1))==pairs1.size
                                dc=count[t+'trial_pairs_'+nm+'_'+designation];duoval(dc,y[p],y[n0],pred[p]-pred[n0],pool[p]-pool[n0])
                                for p1,n1 in pairs1:
                                    l,rr=sel[p1],sel[n1];a=int(ac[p1]);gg=int(g[l]);rule=model.cards[key(gg,a)];assert side(zctx[[l,rr]],rule).tolist()==[True,False]
                                    if designation=='deliberate':
                                        outcome=int(y[p1]-y[n1]);name=t+'first_'+('support' if outcome>0 else 'refute' if outcome<0 else 'tie')
                                        if name not in examples:
                                            examples[name]=dict(source=i,wave=j,rule=rule,field=BANK_NAMES[rule['f']],roots=ids[[l,rr]].tolist(),measured_context=zctx[[l,rr],rule['f']].tolist(),request=a,goal=gg,forecast=pred[[p1,n1]].tolist(),raw_keep=z0[[l,rr]].tolist(),raw_challenge=zz[[p1,n1]].tolist(),signed=y[[p1,n1]].tolist())
                            prior=dict(model.cards);model.confirm(data,bv,sel,ac,y,pairs0)
                            if (j+1)%cfg['epoch']==0:model.discover();genstat(k,nm,prior,model)
                    continue
                obs={};ret={}
                for ar,cmd in ch.items():
                    z,_,_=outcomes(ix,cmd);y=delta(z0,z,g);obs[ar]=y;eq(y,out[t+ar+'_y']);eq(z,out[t+ar+'_z']);assert int(y.sum())==done['scores'][k][ar];co=count[t+ph+'_'+ar];co.update(stats(y));co.update(actions=int((cmd>=0).sum()))
                    w=apol[k,ar].third(b['goal'],raw0,raw1,ex0,o2,req,o3,act2,v0,valid,candidate=True);want=v0.copy();want[at]=cmd;eq(w,want)
                if ph=='trial':
                    for ar in ROLES:assert ad[t+ar]==bool(ar=='current' or obs[ar].sum()>max(0,obs['current'].sum()))
                    continue
                panel[k+str(j)]={a:int(v.sum()) for a,v in obs.items()}
                for ar in ROLES:
                    rr=ar if ad[t+ar] else 'current';ret[ar]=obs[rr];eq(ch[rr],pre[t+ar+'_retained']);eq(ret[ar],out[t+ar+'_used_y']);count[t+'retained_'+ar].update(stats(ret[ar]))
                    w=apol[k,ar].third(b['goal'],raw0,raw1,ex0,o2,req,o3,act2,v0,valid);want=v0.copy();want[at]=ch[rr];eq(w,want)
                zm=np.stack([outcomes(ix,np.where(nom==a,-1,a))[0] for a in range(4)],1);eq(zm,out[t+'measured_z']);yall=delta(z0[:,None],zm,g[:,None]);u=count[t+'opp'];u.update(eligible=len(ix),alternatives=int(allow.sum()),rescuable=int(((yall>0)&allow).any(1).sum()),adverse=int(((yall<0)&allow).any(1).sum()))
                def effect(ac):return np.where(ac<0,0,yall[ix,ac.clip(0)])
                vv,inv=reverse[k].predict(h,c,g,bv,allow);yi=effect(inv);s=count[t+'flip'];s.update(stats(yi));s.update(actions=int((inv>=0).sum()));compare(count[t+'vs_flip'],obs['contrast'],yi,ch['contrast'],inv)
                for nm,mm in [('contrast',md[k,'contrast']),('uniform',md[k,'uniform']),('present',md[k,'present'])]:
                    pp=validation(mm,data,allow);eq(pp,pre[t+nm+'_verify']);i1,i0,ac=pp.T;dpre=vals[nm][i1,ac]-vals[nm][i0,ac];basev=vals['pooled'] if nm!='uniform' else mm.predict(h,c,g,bv,allow,True)[0]
                    dx=basev[i1,ac]-basev[i0,ac];dist=((X[i1]-X[i0])**2).sum(1);co=count[t+'held_duos_'+nm];duoval(co,yall[i1,ac],yall[i0,ac],dpre,dx);co.update(distance_sum=float(dist.sum()),exact=int((dist==0).sum()))
                    for goal in (1,2):
                        for a in range(4):
                            card=mm.cards.get(key(goal,a))
                            if card is None:continue
                            bits=side(data[mm.view],card);sel=(g==goal)&allow[:,a];ev=mm.evidence.get(card['id'],empty());name=t+'scope_'+nm;u=count[name];u.update(opportunities=int(sel.sum()),validated=int(sel.sum()) if min(ev['n'])>0 else 0)
                            if nm!='contrast':continue
                            if j==0:
                                u.update(final_cards=1,both_tested=int(min(ev['n'])>0),real_pairs=ev['pos']+ev['neg']+ev['tie'],has_inform_pair=int(ev['pos']+ev['neg']>0),net_direction_confirmed=int(ev['pos']>ev['neg']),net_direction_reversed=int(ev['neg']>ev['pos']))
                            for l in np.flatnonzero(sel):
                                exact[(k,goal,a,X[l].tobytes())].append((int(ids[l]),bool(bits[l]),int(yall[l,a]),float(vals[nm][l,a]),float(vals['pooled'][l,a])))
                for nm in ('pooled','present','uniform','fixed387','retained387','current'):
                    u=count[t+'vs_'+nm];compare(u,obs['contrast'],obs[nm],ch['contrast'],ch[nm]);u.update(retained_net=int((ret['contrast']-ret[nm]).sum()))
                for nm,pred in list(vals.items())+[('fixed387',bv),('flip',vv)]:
                    u=count[t+'blind_loss_'+nm];aa0=pred[allow];yy0=yall[allow];u.update(n=len(yy0),squared=float(((aa0-yy0)**2).sum()),positive=int((yy0>0).sum()),negative=int((yy0<0).sum()),sgn_right=int(((aa0*yy0)>0).sum()))
                for (hist,stamp),m in snaps.items():
                    if hist!=k:continue
                    a=m.predict(h,c,g,bv,allow)[1];u=count[t+'clock_'+stamp];u.update(stats(effect(a)));u.update(actions=int((a>=0).sum()))
            assert account==set(rec)
            if ph=='practice' and (j+1)%cfg['epoch']==0:seal(f'epoch_{j+1:03}')
    for (k,g,a,x),ls in exact.items():
        hi=sorted(row for row in ls if row[1]);lo=sorted(row for row in ls if not row[1]);co=count[k+'_exact']
        for v,w in zip(hi,lo):
            assert v[0]!=w[0] and abs(v[4]-w[4])<1e-9;duoval(co,np.array([v[2]]),np.array([w[2]]),np.array([v[3]-w[3]]),np.array([v[4]-w[4]]));ex=k+'_exact_'+('support' if v[2]>w[2] else 'refute' if v[2]<w[2] else 'tie')
            if ex not in examples:examples[ex]=dict(source=i,goal=g,req=a,root_fav=v[0],root_other=w[0],signed=[v[2],w[2]],forecast=[v[3],w[3]],pooled=[v[4],w[4]],rule=md[k,'contrast'].cards[key(g,a)])
    return dict(source=i,roots=len(sids),counts=count,physical=phys,examples=examples,accepted=ad,panels=panel)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',default='run1');q=ap.parse_args();r=E/q.run;cfg=js(r/'start.json')['cfg'];ex=js(r/'exit.json');assert ex['complete'];dst=r/'report';dst.mkdir();cc=defaultdict(Counter);ph=defaultdict(Counter);ad=Counter();n=0
    with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as pool:
        for row in pool.map(check,[(r,i) for i in cfg['sources']]):
            save(dst/(str(row['source'])+'.json'),row);n+=row['roots'];ad.update(row['accepted'])
            for k,v in row['counts'].items():cc[k].update(v)
            for k,v in row['physical'].items():ph[k].update(v)
            print('source',row['source'],row['roots'],flush=True)
    assert all(v==Counter(ex['physical'][k]) for k,v in ph.items()) and set(ph)==set(ex['physical']);save(dst/'summary.json',dict(roots=n,physical=ph,counts=cc,accepted=ad));print('verified',n,flush=True)
if __name__=='__main__':main()
