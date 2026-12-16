"""Independent route-level readback of choices and effects, not another fit to held terminal data."""
import os
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[n]='1'
from pathlib import Path
import sys,json,gzip,argparse,math
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
import numpy as np
E=Path(__file__).resolve().parent;sys.path.insert(0,str(E.parent/'contrast_context_v388'))
from learner389 import Trust,design,encode
from channels388 import pick
K=('U','T');MODELS=('old','point','linked');ROLES=('current','retained387','old','point','linked','checked_old','checked_point','checked_linked')
def js(p):return json.loads(p.read_bytes())
def dump(p,a):p.write_text(json.dumps(a,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
def dat(p):
    with np.load(p) as f:return {n:f[n] for n in f.files}
def loadroutes(*files):
    dd={}
    for p in files:
        with gzip.open(p,'rt',encoding='utf8') as f:
            for ky,v,tr,rc in map(json.loads,f):
                ky=tuple(ky);assert ky not in dd;dd[ky]=v,tr,rc
    return dd
def Y(p,z,g):
    if (p&z)!=p:return -1
    return int(bool((p^z)&g))
def detail(row,actual,stats,extra=None):
    assert row['root']==actual['root'] and row['k']==actual['k'];z=actual['raw'];g=row['g'];y0,y1=[Y(*p,g) for p in z];assert actual['y']==[y0,y1]
    stats['tickets']+=1;stats['logical_steps']+=actual['steps']
    if not row['reached']:stats['nonreach']+=1;return
    delta=y1-y0;ad=abs(delta);s=row['old_sides'];condition='nocard' if s is None else ('cross' if s[0]!=s[1] else 'same');stats['reached']+=1
    if delta:
        stats['effect_changed']+=1;stats['change_'+('both' if z[0][0]!=z[1][0] and z[0][1]!=z[1][1] else 'only_keep' if z[0][0]!=z[1][0] else 'only_repair')]+=1
    stats['sign_reversed']+=int(ad==2)
    pr=dict(row['pred']);pr.update(extra or {})
    groups=['all','change' if delta else 'nochange',condition]+(['same_changed'] if condition=='same' and delta else [])+(['reversal'] if ad==2 else [])+(['legal_other'] if row['same_menu'] else [])
    for name in groups:
        stats[name+'/n']+=1
        for r,(f0,f1) in pr.items():
            v=f1-f0;sg=int(v>1e-12)-int(v< -1e-12);k=name+'/'+r+'/';stats[k+'sse']+=(v-delta)**2;stats[k+'level_sse']+=((f0-y0)**2+(f1-y1)**2)/2
            stats[k+'abs_delta_hat']+=abs(v);stats[k+'correct']+=int(delta!=0 and sg*delta>0);stats[k+'wrong']+=int(delta!=0 and sg*delta<0);stats[k+'abstained']+=int(delta!=0 and sg==0)
    return dict(root=row['root'],goal=g,request=row['a'],first_alternative=row['q0'],old_sides=s,raw=z,y=[y0,y1],forecast=pr)
def raw_four(pool,f,actual):
    z=[];steps=0
    for u in (-1,f['q0']):
        ky=(f['root'],u,f['q1'],f['q2']);b,tr,rc=pool[ky+(-1,)];v,tt,ss=pool[ky+(f['a'],)]
        assert tr[:3]==tt[:3] and rc[:3]==ss[:3] and (len(tr)<=3 or tr[3][:2]==tt[3][:2]);z.append([b,v]);steps+=len(tr)+len(tt)
    assert z==actual['raw'] and steps==actual['steps']
def addscore(co,r,y,a):
    co[r+'/observed']+=len(y);co[r+'/take']+=int((a>=0).sum());co[r+'/gain']+=int((y>0).sum());co[r+'/harm']+=int((y<0).sum());co[r+'/net']+=int(y.sum())
def compare(co,x,y,act,ys):
    sel=act[x]!=act[y];z=ys[x][sel]-ys[y][sel];p=x+'>'+y+'/';co[p+'different']+=int(sel.sum());co[p+'better']+=int((z>0).sum());co[p+'worse']+=int((z<0).sum());co[p+'tied']+=int((z==0).sum());co[p+'net']+=int(z.sum())
def process(args):
    r,P,X,i,full=args;cfg=js(r/'start.json')['cfg'];end=js(r/'exit.json');p=r/str(i);pair=P/str(i);extra=X/str(i);warm=dat(p/'historical_practice.npz');tr={(k,n):Trust(cfg['ridge']) for k in K for n in MODELS}
    adopt=js(p/'adopt.json');model=js(p/'frozen.json');action=defaultdict(Counter);qmeas=defaultdict(Counter);check=Counter();examples=defaultdict(list);counter=defaultdict(Counter)
    waves=[json.loads(l)['seconds'] for l in (r/'waves.jsonl').read_text().splitlines()];prevtime=0
    for stage,blocks in [('practice',end['waves']),('trial',1),('blind',cfg['blind_panels'])]:
        for j in range(blocks):
            train=stage=='practice';blind=stage=='blind';b=p/f'{j:03}_{stage}';e=dat(b/'issued.npz');feedback=dat(b/'action_feedback.npz');m=js(b/'done.json');plans=js(b/'hypothesis_predictions.json');qobs=js(b/'quad_feedback.json');rel=js(b/'requests.json')
            assert all(all(z[x]==v for x,v in basic.items()) for z,basic in zip(plans,rel));assert len(plans)==len(qobs)==len(rel)
            mainroutes=loadroutes(b/'actual_routes.jsonl.gz');routes=dict(mainroutes);check['main_actual_routes']+=len(routes);check['main_actual_steps']+=sum(len(tr0) for _,tr0,_ in routes.values());assert len(routes)==m['cost']['physical_routes'] and sum(len(tr0) for _,tr0,_ in routes.values())==m['cost']['physical_full_route_steps']
            sham={};ps=None;actsh=None
            if full and blind:
                sup=loadroutes(pair/f'{j:03}_additional.jsonl.gz');assert not routes.keys()&sup.keys();routes.update(sup);check['sham_extra_routes']+=len(sup)
                sham={(f['k'],f['root']):f for f in js(pair/f'{j:03}_quad_before.json')};ps=dat(pair/f'{j:03}_before.npz');actsh=dat(pair/f'{j:03}_actual.npz')
            for k in K:
                t=k+'_';ids=e[t+'id'];s=e[t+'ordinary_selected'];ii=np.arange(len(ids));g=e[t+'goal'];inc=e[t+'a_current'];O={n:e[t+'a_'+n] for n in ROLES};vs={n:e[t+'v_'+n] for n in MODELS};gs={}
                assert np.array_equal(s,ii) if not train else len(s)<=cfg['n_check']
                for n in MODELS:
                    a=pick(vs[n],e[t+'allow']);assert np.array_equal(a,O[n]);gs[n]=design(vs[n],inc,a,g);assert np.array_equal(tr[k,n].vote(gs[n],a,inc),O['checked_'+n])
                if not train:O['prior_revision']=e[t+'prior_revision_action']
                act={n:u[s] for n,u in O.items()}
                if full and blind:
                    assert np.array_equal(ps[t+'root'],ids);act['sham']=ps[t+'a'][s]
                ks=[tuple(ky) for ky in e[t+'ky'][s]];base=np.array([routes[ky+(-1,)][0] for ky in ks]);assert np.array_equal(feedback[t+'keep'],base);gs0=g[s];ys={}
                for n,a in act.items():
                    z=[routes[ky+(int(v),)] for ky,v in zip(ks,a)];bits=[zz[0] for zz in z];y=np.array([Y(a,b,goal) for a,b,goal in zip(base,bits,gs0)],int);ys[n]=y;meta=actsh if n=='sham' else feedback
                    assert np.array_equal(y,meta[t+('' if n=='sham' else n+'_')+'y']);assert np.array_equal(bits,meta[t+('' if n=='sham' else n+'_')+'bits'])
                    if n!='sham':assert sum(y)==m['scores'][k][n] and np.array_equal([len(zz[1]) for zz in z],feedback[t+n+'_steps'])
                    addscore(action[stage+':'+k],n,y,a)
                if stage=='trial':assert adopt[k]==(int(ys['checked_linked'].sum())>max(0,int(ys['current'].sum())))
                if blind:
                    whom='checked_linked' if adopt[k] else 'current';ys['selected']=ys[whom];act['selected']=act[whom];addscore(action['blind:'+k],'selected',ys[whom],act[whom])
                for x,y in [('point','old'),('linked','point'),('linked','old'),('checked_linked','linked'),('checked_linked','checked_point'),('checked_linked','checked_old'),('checked_linked','current'),('linked','current')]+([('linked','prior_revision')] if not train else [])+([('linked','sham'),('sham','point')] if full and blind else []):
                    compare(action[stage+':'+k],x,y,act,ys)
                prior=e[t+'prior_revision_action'];co=counter[stage+':'+k];co['eligible']+=len(ids);co['later_action_changed_by_new_fit']+=int((O['linked']!=prior).sum());co['linked_vs_point_changed_here']+=int((O['linked']!=O['point']).sum());co['checked_vs_unchecked']+=int((O['linked']!=O['checked_linked']).sum())
                if train:
                    for n in MODELS:
                        diff=act[n]!=act['current']
                        if diff.any():tr[k,n].observe(gs[n][s][diff],(ys[n]-ys['current'])[diff])
            for f,z in zip(plans,qobs):
                k=f['k'];raw_four(mainroutes,f,z);aux=sham[(k,f['root'])]['pred'] if sham else None;add={'sham':aux} if aux is not None else None;ss=stage+':'+k
                case=detail(f,z,qmeas[ss],add)
                if train:
                    window='pre10' if prevtime<600 else 'pre20' if prevtime<1200 else 'late';detail(f,z,qmeas[window+':'+k],add)
                if blind:
                    detail(f,z,qmeas['alltest:'+k],add)
                    if case and (abs(z['y'][0]-z['y'][1])==2 or (f['old_sides'] is not None and len(set(f['old_sides']))==1 and z['y'][0]!=z['y'][1])):examples[k].append(dict(case,source=i,where='main',panel=j))
            if train:prevtime=waves[j]
            if full and blind:
                ef=extra/f'{j:03}_blind';more=loadroutes(ef/'additional.jsonl.gz');check['precision_extra_routes']+=len(more);check['precision_extra_steps']+=sum(len(z[1]) for z in more.values());assert not routes.keys()&more.keys();routes.update(more);fr=js(ef/'forecasts.json');re=js(ef/'effect_feedback.json');assert len(fr)==len(re);unique={(v['k'],v['root']) for v in plans}
                for f,z in zip(fr,re):
                    k=f['k'];assert (k,f['root']) not in unique;unique.add((k,f['root']));raw_four(routes,f,z);case=detail(f,z,qmeas['extension:'+k]);detail(f,z,qmeas['alltest:'+k])
                    if case and abs(z['y'][0]-z['y'][1])==2:examples[k].append(dict(case,source=i,where='extension',panel=j))
    for k in K:
        for n in MODELS:
            rec=model[k]['trust'][n];assert rec['n']==tr[k,n].n and np.allclose(rec['w'],tr[k,n].w,atol=2e-11,rtol=0)
        cc=counter['history:'+k];cc['warm_actual_pairs']=len(warm.get(k+'_g',[]));cc['fit_pairs']=model[k]['n_pairs'];cc['adopted']=int(adopt[k]);source=js(p/'initial.json')[k]['hypotheses'];target=model[k]['hypotheses']
        for n in ('point','linked'):
            cc[n+'_domains']=len(target[n]);cc[n+'_new_condition_sets']=sum(set(map(tuple,v['terms']))!=set(map(tuple,source[n].get(key,{}).get('terms',[]))) for key,v in target[n].items())
    return dict(source=i,actions=action,effects=qmeas,changes=counter,check=check,examples=examples)
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--wire',action='store_true');pa.add_argument('--primary-only',action='store_true');a=pa.parse_args();r=E/('wire1' if a.wire else 'run1');p=E/('pair_wire1' if a.wire else 'pair1');x=E/('extra_wire1' if a.wire else 'extra1');full=not a.primary_only
    for path in ([r,p,x] if full else [r]):assert js(path/'exit.json')['complete']
    d=r/('report' if full else 'primary_report');d.mkdir();cfg=js(r/'start.json')['cfg'];args=[(r,p,x,i,full) for i in cfg['sources']]
    with ProcessPoolExecutor(max_workers=min(4,len(args))) as ex:rr=list(ex.map(process,args))
    summary={key:defaultdict(Counter) for key in ('actions','effects','changes')};co=Counter();examples=[]
    for row in rr:
        dump(d/f"source_{row['source']}.json",row);co.update(row['check'])
        for key in summary:
            for k,v in row[key].items():summary[key][k].update(v)
        for k,vals in row['examples'].items():examples.extend(dict(v,history=k) for v in vals)
    for row in rr:
        for k in K:
            ck=row['changes']['history:'+k];assert ck['fit_pairs']==ck['warm_actual_pairs']+row['effects']['practice:'+k]['reached']
    mainexit=js(r/'exit.json');assert co['main_actual_routes']==sum(z['physical_routes'] for z in mainexit['totals'].values());assert co['main_actual_steps']==sum(z['physical_full_route_steps'] for z in mainexit['totals'].values())
    if full:
        assert co['precision_extra_steps']==js(x/'exit.json')['physical']['new_steps'];assert co['sham_extra_routes']==js(p/'exit.json')['actual'].get('new_routes',0)
    dump(d/'summary.json',dict(**summary,check=co,main=mainexit,extended=full));dump(d/'contrary_examples.json',examples)
if __name__=='__main__':main()
