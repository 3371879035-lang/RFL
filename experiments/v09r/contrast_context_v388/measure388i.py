"""Independently read the four real trajectories, their submitted/executed receipts, sealed question, and subsequent proposal training."""
from policy388 import E,js
from channels388 import bank,side,yval,BANK_NAMES
from factor_model import design,ExperimentChoice
from audit385 import eq,near,save,pack
from learn384 import features
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse,json,gzip,numpy as np
def probe(args):
    root,i,parent=args;cfg=js(root/'start.json')['cfg'];d=root/str(i);old=js(parent/str(i)/'frozen388.json');models={k:ExperimentChoice(cfg['ridge']) for k in 'UT'};roll=defaultdict(Counter);phys=defaultdict(Counter);ex={};panels={};seen=set()
    for ph in ('practice','blind'):
        held=ph=='blind'
        if held:
            w=pack(d/'experiment_weights.npz');wid=len(design(np.zeros(10,int),0,False,dict(f=0,cut=0,sg=1),0,1))
            for k in 'UT':models[k].fit(wid);near(models[k].W,w[k])
        for j in range(cfg['rounds']):
            p=d/f'{j:03}_{ph}';issued=js(p/'issued.json');actual=js(p/'actual.json');before=pack(p/'before.npz');early=pack(p/'early.npz');s2=pack(p/'t2_issued.npz');tickets=issued['experiments'];ri={};n=len(before['root']);positions={int(v):l for l,v in enumerate(before['root'])};days=set(positions);assert not days.intersection(seen);seen.update(days);gen=np.random.default_rng(np.random.SeedSequence([cfg['lottery'],i,j,(0 if ph=='practice' else 1)]));near(before['coin'],gen.random(n));gen.permutation(n);gen.random(n);gen.random(n);gen.random(n);gen.random((n,4));gen.integers(5,size=n)
            rank=gen.random((n,4));ale=gen.random((n,4));order=gen.random(n);used=set()
            with gzip.open(p/'factor_routes.jsonl.gz','rt',encoding='utf8') as f:
                for row in f:
                    ky,z,tr,receipts=json.loads(row);ky=tuple(ky);assert ky not in ri and len(tr)<=cfg['max_route'];ri[ky]=(z,tr,receipts)
                    for ts,(nom,sub,done) in enumerate(receipts):
                        want=ky[1+ts];assert tr[ts][1:]==[nom,done] and sub==(nom if want<0 else want)
                    assert len(receipts)==min(4,len(tr))
            pp=phys[ph];routes=len(ri);steps=sum(len(v[1]) for v in ri.values());assert steps==actual['physical_replay_steps'] and routes==actual['physical_replay_routes'];pp.update(screened=issued['screened'],routes=routes,route_steps=steps,questions=len(tickets))
            for k in 'UT':
                opp=issued['opportunities'][k];rr=[o for o in opp if o[4]];wanted=sorted(rr,key=lambda o:(order[positions[o[0]]],positions[o[0]]))[:cfg['nq']];pool=[t for t in tickets if t['k']==k];eq([r[0] for r in wanted],[t['root'] for t in pool]);rules=old[k+'_contrast']['cards']
                for rt,g,allow,allc,mutable in opp:
                    mask=[a for a in range(4) if allow[a] and f'{g}:{a}' in rules];eq(allc,mask);eq(mutable,[a for a in mask if rules[f'{g}:{a}']['f']>=13])
                z=roll[k+'_'+ph+'_reach'];z.update(sites=len(opp),card=sum(bool(o[3]) for o in opp),mutable=len(rr),selected=len(pool))
            panel=defaultdict(Counter)
            for ticket,ans in zip(tickets,actual['receipts'],strict=True):
                k=ticket['k'];t=k+'_';r=ticket['root'];l=positions[r];g=ticket['goal'];a=ticket['a'];assert g==before['goal'][l];q1=ticket['q1'];q2=ticket['q2'];rule=ticket['rule'];assert rule==old[k+'_contrast']['cards'][f'{g}:{a}']
                opt=next(q[4] for q in issued['opportunities'][k] if q[0]==r);assert a==max(opt,key=lambda u:rank[l,u]);near(ticket['earlylot'],ale[l]);near(ticket['slotlot'],rank[l]);near(ticket['lot'],order[l])
                keep=ri[(r,-1,q1,q2,-1)][1];assert keep[:3]==ticket['keep_prefix'] and len(keep)>3 and q2==s2[t+'req2'][l]
                assert q1==(int(before['offer'][l]) if early[t+'e'][l] else keep[1][1])
                hfun=lambda tr:bank([tr[0][0]+[tr[0][1]]],[tr[1][0]+[tr[1][1]]],[tr[0][2]])
                sb=bool(side(hfun(keep),rule)[0]);nom=keep[0][1];assert ticket['nom0']==nom and sb==ticket['side']
                x=design(keep[0][0]+[nom],keep[0][2],sb,rule,a,g);near(x,ticket['x']);ar=max((act for act in range(4) if act!=nom),key=lambda w:ale[l,w]);assert ar==ticket['rand']
                if held:la,val=models[k].offer(x,nom,ale[l]);near(val,ticket['scores']);assert la==ticket['learn']
                for role in (('rand','learn') if held else ('rand',)):
                    u=ticket[role];assert u!=nom;zs=[];bs=[];cost=0
                    for e in (-1,u):
                        keys=((r,e,q1,q2,-1),(r,e,q1,q2,a));used.update(keys);z0,b0,_=ri[keys[0]];za,alt,_=ri[keys[1]]
                        assert b0[:3]==alt[:3] and (len(b0)>3)==(len(alt)>3) and (len(b0)<=3 or b0[3][:2]==alt[3][:2]);zs.append([z0,za]);bs.append(b0);cost+=len(b0)+len(alt)
                    b0,b1=bs;assert b0[0][:2]==b1[0][:2];reach=len(b1)>3;sb1=bool(side(hfun(b1),rule)[0]) if len(b1)>=2 else None;yy=[int(yval(np.array(o),np.array(v),np.array(g))) for o,v in zs];flip=bool(reach and sb1!=sb);different=yy[0]!=yy[1];info=bool(flip and different);fav=(int(yy[0]-yy[1]) if sb else int(yy[1]-yy[0])) if flip else None;same=False
                    if reach:
                        def xx(z):return features(np.array([g]),np.array([z[2][0]+[z[2][1]]]),np.array([q2]),np.array([z[3][0]+[z[3][1]]]),np.array([z[2][2]]))
                        same=bool(np.array_equal(xx(b0),xx(b1)))
                    changed=b0[0][2]!=b1[0][2];assert ans[role]==dict(raw=zs,y=yy,early_changed=int(changed),reach=int(reach),side=[sb,sb1],flip=int(flip),effect_changed=int(different),inform=int(info),fav=fav,same_x=int(same),steps=cost)
                    c=roll[t+ph+'_'+role];add=dict(n=1,steps=cost,early_changed=int(changed),reach=int(reach),flip=int(flip),inform=int(info),change_effect=int(different),change_without_cross=int(different and not flip),same_x=int(same),flip_exact_x=int(same and flip),inform_exact_x=int(same and info),support=int(fav is not None and fav>0),refute=int(fav is not None and fav<0),tie_if_flip=int(flip and fav==0),ordinary_gain=int(yy[0]>0),changed_gain=int(yy[1]>0),ordinary_harm=int(yy[0]<0),changed_harm=int(yy[1]<0),sign_reversal=int(yy[0]*yy[1]<0),net_change=int(yy[1]-yy[0]));c.update(add);panel[k+'_'+role].update(add)
                    field=roll[t+ph+'_field_'+str(rule['f'])+'_'+role];field.update(n=1,flips=int(flip),inform=int(info),supports=add['support'],refutes=add['refute'])
                    if not held:models[k].see(x,u,flip,info)
                    elif fav not in (None,0):
                        label=t+'example_'+role+'_'+('support' if fav>0 else 'refute')
                        if label not in ex:ex[label]=dict(source=i,panel=j,root=r,goal=g,rule=rule,field=BANK_NAMES[rule['f']],earlier_requests=[nom,u],early_executed=[b0[0][2],b1[0][2]],same_middle_submissions=[q1,q2],late_request=a,condition_value=[int(hfun(s)[0,rule['f']]) for s in bs],favorable=[sb,sb1],same_decision_X=same,raw_terminal=zs,repair_value=yy,steps=cost)
                if held:
                    v,w=ans['learn'],ans['rand'];rr=roll[t+'paired'];rr.update(n=1,different_nomination=int(ticket['learn']!=ticket['rand']),only_learn=int(v['inform']>w['inform']),only_random=int(v['inform']<w['inform']),net_inform=v['inform']-w['inform'],net_flip=v['flip']-w['flip'],step_difference=v['steps']-w['steps'])
            assert used==set(ri);panels[ph+str(j)]=panel
    return dict(source=i,counts=roll,physical=phys,examples=ex,panels=panels)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',default='irun1');q=ap.parse_args();r=E/q.run;s=js(r/'start.json');exit0=js(r/'exit.json');assert exit0['complete'];dst=r/'report';dst.mkdir();ct=defaultdict(Counter);ph=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=min(4,len(s['cfg']['sources']))) as pool:
        for row in pool.map(probe,[(r,i,E/s['parent']) for i in s['cfg']['sources']]):
            save(dst/f"{row['source']}.json",row)
            for k,v in row['counts'].items():ct[k].update(v)
            for k,v in row['physical'].items():ph[k].update(v)
    assert set(ph)==set(exit0['physical']) and all(v==Counter(exit0['physical'][k]) for k,v in ph.items());save(dst/'summary.json',dict(counts=ct,physical=ph));print('four-route trials verified',sum(x['questions'] for x in ph.values()))
if __name__=='__main__':main()
