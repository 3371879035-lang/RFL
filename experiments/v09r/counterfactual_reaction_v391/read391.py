"""Reconstruct decisions and causal comparisons from issued policies and real native paths; no simulator redraw."""
from pathlib import Path
import json,gzip,argparse,os
for nm in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[nm]='1'
from program391 import Program,MODES,PRE_NAMES,LIVE_NAMES,RECEIPT_NAMES,livefeatures,categories,util,names
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
E=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_bytes())
def write(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,allow_nan=False,ensure_ascii=False,indent=2)
def dat(p):
    with np.load(p) as f:return {k:f[k] for k in f.files}
def gz(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return list(map(json.loads,f))
def put(c,Y,cmd=None):
    c.update(n=len(Y),safe_gain=int((Y>0).sum()),loss=int((Y<0).sum()),net=int(Y.sum()))
    if cmd is not None:c['submitted_correction']+=int((cmd>=0).sum())
def cmp(c,a,b,y,z):
    mask=np.any(a!=b,axis=1);d=y-z;assert (d[~mask]==0).all()
    c.update(n=len(d),changed=int(mask.sum()),better=int((d>0).sum()),worse=int((d<0).sum()),equal_changed=int((mask&(d==0)).sum()),net=int(d.sum()))
def readsrc(args):
    q,i,cfg,exit0=args;p=q/str(i);A=defaultdict(Counter);cmp0=defaultdict(Counter);can=defaultdict(Counter);pred=defaultdict(Counter);loc=defaultdict(Counter);inquiry=defaultdict(Counter);cost=Counter();ad=js(p/'adopt.json');ex={};gens=Counter();hist=defaultdict(set);num=0;M={};ret={};evidence=defaultdict(Counter);audit_ch=Counter()
    for k in 'UT':
        for m in MODES:M[k,m]=Program.empty(m);ret[k,m]=M[k,m]
    for ph,ct in [('practice',exit0['waves']),('trial',1),('blind',cfg['blind_panels'])]:
        for j in range(ct):
            b=p/f'{j:03}_{ph}';d=js(b/'done.json');cat=d['section'];F=dat(b/'before_first.npz');O=dat(b/'before_terminal.npz');T=dat(b/'terminal_bits.npz');pf={tuple(key):(o,s,e) for key,o,s,e in gz(b/'prefix_feedback.jsonl.gz')};acts={tuple(key):(bits,tr,rc) for key,bits,tr,rc in gz(b/'native_routes.jsonl.gz')};required=set();charged=sum(len(s) for _,s,_ in pf.values());steps=sum(len(tr) for _,tr,_ in acts.values());assert charged==d['cost']['native_preview_steps'] and steps==d['cost']['native_terminal_steps'] and len(acts)==d['cost']['native_routes'];cost.update(routes=len(acts),terminal_steps=steps,preview_steps=charged)
            if cat=='check' and j%cfg['cycle']==cfg['cycle']-cfg['validation_waves']:
                num+=1;packed=js(p/f'generation_{num:03}_offered.json');roots=js(p/f'generation_{num:03}_fit_roots.json')
                for k in 'UT':
                    assert len(roots[k])==len(set(roots[k])) and set(roots[k])<=hist[k] and len(roots[k])<=cfg['max_fit_roots']
                    for m in MODES:
                        M[k,m]=Program.load(packed[k]['current_'+m]);assert ret[k,m].state()==packed[k]['retained_'+m]
                audit_ch.clear()
            for k in 'UT':
                t=k+'_';id=F[t+'ids'];ky=F[t+'ky'];g=F[t+'g'];pre=F[t+'pre'];ab=F[t+'ab'];fr=F[t+'case'];obs=O[t+'obs'];arr=O[t+'arr'];nom=O[t+'nom'];s=O[t+'sel'];n=len(s);idx=np.arange(n);bits=T[t+'bits'];C=categories(bits,g[s]);Y=util(C);assert (Y[:,0,0]==0).all();assert pre.shape[-1]==len(PRE_NAMES)
                # No information from any later route entered previous-phase policies or the open/receipt controls.
                mods={f'{nm}_{m}':ds[k,m] for nm,ds in [('raw',M),('ret',ret)] for m in MODES};moves={};ys={};moves['reference']=np.c_[np.zeros(n,int),np.full(n,-1)];moves['challenger']=np.c_[np.ones(n,int),np.full(n,-1)];moves['legacy_case']=np.c_[fr[s].astype(int),np.full(n,-1)];ys.update(reference=Y[:,0,0],challenger=Y[:,1,0],legacy_case=Y[idx,fr[s].astype(int),0])
                if cat=='discover':hist[k].update(int(v) for v in id[s])
                for h in range(len(id)):
                    for u in range(2):
                        key=tuple(ky[h])+(ab[h,u],);o,su,ac=pf[key];assert len(su)==4 and arr[h,u]==(len(o)==5)
                        if arr[h,u]:assert nom[h,u]==o[4][9] and np.array_equal(obs[h,u],livefeatures(o[3],o[4],su[3],ac[3]))
                for l,h in enumerate(s):
                    for u in range(2):
                        base=tuple(ky[h])+(ab[h,u],);o,su,ac=pf[base]
                        for a in range(-1,4):
                            act=-1 if not arr[h,u] or a==nom[h,u] else a;key=base+(act,);required.add(key);gb,tr,rc=acts[key];assert gb==bits[l,u,a+1] and [v[1] for v in rc[:4]]==su and [v[2] for v in rc[:4]]==ac
                            if arr[h,u]:assert tr[4][0]+[tr[4][1]]==o[4] and rc[4][1]==(nom[h,u] if act<0 else act)
                            else:assert len(tr)==4 and act==-1
                for nm,md in mods.items():
                    ut,_,_=md.start(pre[:,0]);ar,prob,leaf=md.respond(pre,obs,arr,nom);assert np.array_equal(ut,F[t+nm+'_first']) and np.array_equal(ar,O[t+nm+'_response']) and np.array_equal(leaf,O[t+nm+'_leaf']) and np.allclose(prob,O[t+nm+'_pred'],atol=1e-7)
                    if md.mode=='open':assert np.array_equal(F[t+nm+'_fixed_response'],ar)
                    unit=ut[s];act=ar[s][idx,unit];moves[nm]=np.c_[unit,act];ys[nm]=Y[idx,unit,act+1]
                    for u,label in enumerate(('reference_first','challenger_first')):
                        act=ar[s,u];name=nm+'/'+label;moves[name]=np.c_[np.full(n,u),act];ys[name]=Y[idx,u,act+1]
                    if ph=='blind' and nm.startswith('raw_'):
                        for u in (0,1):
                            tag=k+'/'+nm+'/'+str(u);rec=can[tag];allY=Y[:,u];before=allY[:,0];new=ys[nm+'/'+('reference_first','challenger_first')[u]];best=allY.max(1);possible=(before<1)&(best==1);already=(C[:,u,0]==3);r=ar[s,u]
                            rec.update(n=n,landed=int(arr[s,u].sum()),terminal_before_fourth=int((~arr[s,u]).sum()),already_safe=int((before==1).sum()),initial_gain_with_loss=int(already.sum()),tradeoff_reversible=int((already&(best==1)).sum()),tradeoff_rescued=int((already&(new==1)).sum()),can_make_safe=int(possible.sum()),made_safe=int((possible&(new==1)).sum()),spoiled_safe=int(((before==1)&(new<1)).sum()),could_improve_any=int((best>before).sum()),improved=int((new>before).sum()),degraded=int((new<before).sum()),both_goals_after=int((bits[idx,u,r+1]==3).sum()))
                        if md.mode!='scalar':
                            z=pred[k+'/'+nm];valid=arr[s,:,None]&(np.arange(-1,4)!=nom[s,:,None]);p0=prob[s];label=eye4(C);zz=p0[valid];tt=label[valid];cc=C[valid];z.update(n=len(cc),joint_brier=float(((zz-tt)**2).sum()),nll=float(-np.log(np.maximum(zz[np.arange(len(cc)),cc],1e-12)).sum()),danger_brier=float(((zz[:,2:].sum(1)-(cc>=2))**2).sum()),gain_loss_brier=float(((zz[:,3]-(cc==3))**2).sum()),gain_loss_n=int((cc==3).sum()))
                        acmd=moves[nm];units=acmd[:,0];chosen=acmd[:,1];nodefields=[x for x in md.resp.nodes if 'field' in x];z=loc[k+'/'+nm];z.update(n=n,first_alt=int(units.sum()),rx=int((chosen>=0).sum()),effective_rx=int(((chosen>=0)&(chosen!=nom[s][idx,units])&arr[s][idx,units]).sum()),post_splits=sum(v['field']>=len(PRE_NAMES) for v in nodefields),all_splits=len(nodefields),sensor_splits=sum(v['field']>=len(PRE_NAMES)+len(RECEIPT_NAMES) for v in nodefields))
                if ph=='trial':
                    choice='ret_live' if ys['ret_live'].sum()>0 else 'reference'
                    if ys['raw_live'].sum()>ys[choice].sum():choice='raw_live'
                    assert choice==ad[k]
                if ph=='blind':ys['selected']=ys[ad[k]];moves['selected']=moves[ad[k]]
                for name,y in ys.items():
                    if name!='selected' or ph=='blind':assert int(y.sum())==d['scores'][k][name]
                    put(A[cat+'/'+k+'/'+name],y,moves[name][:,1])
                for aa,bb in [('raw_live','raw_open'),('raw_live','raw_receipt'),('raw_live','raw_scalar'),('ret_live','ret_open'),('ret_live','reference'),('raw_live','reference')]+[(a+'/'+u,b0+'/'+u) for u in ('reference_first','challenger_first') for a,b0 in [('raw_live','raw_open'),('raw_live','raw_receipt'),('raw_live','raw_scalar'),('raw_live','ret_live')]]:
                    cmp(cmp0[cat+'/'+k+'/'+aa+'>'+bb],moves[aa],moves[bb],ys[aa],ys[bb])
                if ph=='blind':
                    for u,label in [(0,'reference_first'),(1,'challenger_first')]:
                        o='raw_open/'+label;l='raw_live/'+label
                        for jj in np.flatnonzero(ys[o]!=ys[l]):
                            kk=s[jj];ro=int(moves[o][jj,1]);rl=int(moves[l][jj,1]);key=k+'/'+label+('/better' if ys[l][jj]>ys[o][jj] else '/worse')
                            ex.setdefault(key,dict(source=i,history=k,panel=j,root=int(id[kk]),goal=int(g[kk]),first=int(ab[kk,u]),no_extra=int(bits[jj,u,0]),base=int(bits[jj,0,0]),open=ro,live=rl,open_end=int(bits[jj,u,ro+1]),live_end=int(bits[jj,u,rl+1]),receipt=pf[tuple(ky[kk])+(ab[kk,u],)][2][-1],public4=pf[tuple(ky[kk])+(ab[kk,u],)][0][-1]))
                if cat=='check':
                    for m in MODES:
                        for tag,nm in [('new','raw'),('old','ret')]:audit_ch[k+'/'+m+'/'+tag]+=int(ys[nm+'_'+m].sum())
                q=O[t+'priority'];dz=O[t+'disagreed'];ic=inquiry[cat+'/'+k];ic.update(pool=len(id),tested=n,disagreements_in_pool=int(dz.sum()),disagreements_tested=int(dz[s].sum()),new_action_class=int((~fr[s]).sum()),different_followup_effects=int((Y.max(2)!=Y.min(2)).any(1).sum()),can_make_safe=int(((Y.max(axis=(1,2))==1)&(Y[:,1,0]<=0)).sum()),charged_preview=d['cost'][k+'/preview_steps'],charged_terminal=d['cost'][k+'/full_steps'])
            assert required==acts.keys()
            if cat=='check' and j%cfg['cycle']==cfg['cycle']-1:
                log=js(p/f'generation_{num:03}_decision.json')
                for k in 'UT':
                    for m in MODES:
                        key=k+'/'+m;rec=log[key]
                        nc=audit_ch[key+'/new'];oc=audit_ch[key+'/old'];assert nc==rec['proposed'] and oc==rec['incumbent'] and rec['adopted']==(nc>oc);gens[key+'/checked']+=1;gens[key+'/adopted']+=int(nc>oc);gens[key+'/tied']+=int(nc==oc)
                        if nc>oc:ret[k,m]=M[k,m]
    frozen=js(p/'frozen.json')
    for k in 'UT':
        for m in MODES:
            assert M[k,m].state()==frozen[k]['current_'+m] and ret[k,m].state()==frozen[k]['retained_'+m]
    return dict(actions=A,compares=cmp0,recovery=can,forecasts=pred,structure=loc,inquiry=inquiry,physical=cost,generations=gens,chosen=ad,examples=ex,i=i)
def eye4(c):return np.eye(4)[c]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=E/('wire1' if w else 'run1');en=js(r/'exit.json');assert en['complete'];cfg=js(r/'start.json')['cfg'];o=r/'readout';o.mkdir();D={k:defaultdict(Counter) for k in ('actions','compares','recovery','forecasts','structure','inquiry')};co=Counter();ge=Counter();pol=Counter();examples={}
    with ProcessPoolExecutor(max_workers=min(6,len(cfg['sources']))) as ex:
        for v in ex.map(readsrc,[(r,i,cfg,en) for i in cfg['sources']]):
            write(o/f"source_{v['i']}.json",v);co.update(v['physical']);ge.update(v['generations']);pol.update(k+'/'+s for k,s in v['chosen'].items())
            for k,V in D.items():
                for nm,z in v[k].items():V[nm].update(z)
            for k,z in v['examples'].items():examples.setdefault(k,z)
    for k,lab in [('routes','native_routes'),('terminal_steps','native_terminal_steps'),('preview_steps','native_preview_steps')]:assert co[k]==sum(v[lab] for v in en['totals'].values())
    write(o/'summary.json',dict(**D,physical=co,generations=ge,chosen=pol,examples=examples))
if __name__=='__main__':main()
