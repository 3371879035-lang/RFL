"""Which of the tested hypotheses actually applies again? Only exact public state/action keys; no policy is fitted to new outcomes."""
from policy387 import E
from audit385 import js,save,eq,delta
import argparse,numpy as np
from collections import defaultdict,Counter
def sig(x,a):return (np.ascontiguousarray(x+0.,dtype='float64').tobytes(),int(a))
def add(tab,key,y):tab.setdefault(key,[0,0,0])[int(y)+1]+=1
def stage(a):
    n=sum(a)
    if not n:return 'unseen'
    if a[2] and a[0]:return 'positive_and_harm'
    if a[2] and a[1]:return 'positive_and_neutral'
    if a[2]:return 'only_positive'
    if a[0] and a[1]:return 'negative_and_neutral'
    if a[0]:return 'only_negative'
    return 'only_neutral'
def one(d,y,fin,cfg,ycfg):
    st={};counts=defaultdict(Counter);examples={};empty=[0,0,0]
    with np.load(d/'initial_memory.npz') as p:
        for k in ('U','T'):
            t=k+'_';old={};new={};st[k]=(old,new)
            for x,a,v in zip(p[t+'X'],p[t+'A'],p[t+'Y']):add(old,sig(x,a),v)
    for j in range(fin):
        f=d/f'{j:03}_practice'
        with np.load(f/'predictions_before_outcomes.npz') as z,np.load(f/'terminal.npz') as o:
            for k in st:
                t=k+'_';r=t+'inquire_';xx=z[t+'features'][z[r+'sel']];aa=z[r+'aa'];yy=o[r+'y'];u,v=np.where(aa>=0)
                for ix,side in zip(u,v):add(st[k][1],sig(xx[ix],aa[ix,side]),yy[ix,side])
    for k,(o,n) in st.items():
        c=counts[k+'_practice']
        for name,dd in [('old',o),('fresh',n)]:
            c[name+'_distinct_keys']=len(dd);c[name+'_observations']=sum(sum(v) for v in dd.values());c[name+'_conflicting_rescue_harm']=sum(1 for v in dd.values() if v[0] and v[2]);c[name+'_repeated']=sum(sum(v)>=2 for v in dd.values())
    datasets=[('A',d,cfg,'inquire')]
    if y is not None:datasets.append(('B',y,ycfg,'aligned'))
    for label,src,cf,role in datasets:
        for j in range(cf['blind_panels']):
            f=src/f'{j:03}_blind'
            with np.load(f/'predictions_before_outcomes.npz') as z,np.load(f/'terminal.npz') as out,np.load(f/'before.npz') as b:
                for k,(old,new) in st.items():
                    t=k+'_';at=z[t+'elig'];xx=z[t+'features'];ch=z[t+role+'_candidate'];legal=z[t+'allow'];bz=out[t+'base_z'][at];allz=out[t+'measured_z'];yall=delta(bz[:,None],allz,b['goal'][at,None]);ids=b['root'][at];c=counts[k+label+'_overall'];c.update(sites=len(xx));signed=np.where(ch<0,0,yall[np.arange(len(ch)),ch.clip(0)]);eq(signed,out[t+role+'_y'])
                    for l,x in enumerate(xx):
                        possible=matching=same_rescue=nc=ns=False
                        for a in np.flatnonzero(legal[l]):
                            key=sig(x,a);o=old.get(key,empty);n=new.get(key,empty);tot=[i+j for i,j in zip(o,n)];y0=int(yall[l,a]);chosen=(ch[l]==a)
                            if y0>0:possible=True;matching|=sum(tot)>0;same_rescue|=tot[2]>0;nc|=sum(n)>0;ns|=n[2]>0
                            for tag,rec in [('all_',tot),('fresh_',n)]:
                                q=counts[k+label+'_'+tag+stage(rec)];q.update(options=1,gain=int(y0>0),harm=int(y0<0),chosen=int(chosen),chosen_gain=int(chosen and y0>0),chosen_harm=int(chosen and y0<0))
                            c.update(options=1,gain_options=int(y0>0),gain_matched=int(y0>0 and sum(tot)>0),gain_after_rescue=int(y0>0 and tot[2]>0),chosen=int(chosen),chosen_gain=int(chosen and y0>0),chosen_harm=int(chosen and y0<0),chosen_after_rescue=int(chosen and tot[2]>0),chosen_after_rescue_gain=int(chosen and tot[2]>0 and y0>0),chosen_after_rescue_harm=int(chosen and tot[2]>0 and y0<0))
                            name=k+label+'_repeat_rescue_then_'+('harm' if y0<0 else 'gain' if y0>0 else 'neutral')
                            if chosen and n[2] and name not in examples:examples[name]=dict(root=int(ids[l]),action=int(a),earlier_paid=list(n),older=list(o),panel=j,native_base=int(bz[l]),native_candidate=int(allz[l,a]),signed=y0)
                        c.update(rescuable_roots=int(possible),rescuable_matching=int(matching),rescuable_with_old_or_fresh_positive=int(same_rescue),rescuable_with_fresh_match=int(nc),rescuable_with_fresh_positive=int(ns))
    return dict(counts=counts,examples=examples)
def main():
    a=argparse.ArgumentParser();a.add_argument('--wire',action='store_true');args=a.parse_args();name='wire1' if args.wire else 'run1';root=E/name;y=E/('y'+name);r=root/'applicability';assert js(root/'exit.json')['complete'] and js(y/'exit.json')['complete'];r.mkdir();cfg=js(root/'start.json')['cfg'];cy=js(y/'start.json')['cfg'];fin=js(root/'train_end.json')['waves'];aggregate=defaultdict(Counter)
    for i in cfg['sources']:
        row=one(root/str(i),y/str(i),fin,cfg,cy);save(r/(str(i)+'.json'),row)
        for k,c in row['counts'].items():aggregate[k].update(c)
    save(r/'summary.json',dict(counts=aggregate));print('matched',len(cfg['sources']))
if __name__=='__main__':main()
