"""Relate actual past counterexamples to actual later practice without treating a nomination as a label."""
from read390 import E,K,js,dat,readroutes,scores,cross,yof,Counter,defaultdict,np,json,ProcessPoolExecutor,argparse
def write(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)
def once(inp):
    main,x,i,cfg=inp;d=x/str(i);p=main/str(i);params=js(d/'calibrated.json');ad=js(d/'adopt.json');rec={k:js(d/(k+'_confirmed_history.json')) for k in K};bywave=defaultdict(list);out={n:defaultdict(Counter) for n in ('cases','pairs','actions','comparisons','selectors','cost')};examples={}
    for k in K:
        for h,r in enumerate(rec[k]):bywave[r['wave']].append((k,h,r))
    for j,li in bywave.items():
        old=p/f'{j:03}_practice';req=js(old/'tickets_before_terminals.json');Q=dat(old/'actual.npz')['quad_bits'];lookup={(z['k'],z['root'],z['g'],z['a'],z['why']):n for n,z in enumerate(req) if z['arm']=='active'}
        for k,h,r in li:
            n=lookup[k,r['root'],r['goal'],r['a'],r['why']];assert Q[n].tolist()==r['bits'];assert list(yof(Q[n,:,0],Q[n,:,1],r['goal']))==r['y'] and r['y'][0]!=r['y'][1]
    trialparts={};weights={}
    for name,ph,j in [('calibrate','trial',0),('tryout','trial',0)]+[(f'blind_{b:03}','blind',b) for b in range(cfg['blind_panels'])]:
        cat='blind' if ph=='blind' else name;dd=d/name;old=p/f'{j:03}_{ph}';O=dat(dd/'ordinary_before.npz');rq=js(dd/'cases_before.json');res=js(dd/'case_feedback.json');gr=js(dd/'pairs_before.json');pool=readroutes(old/'native_routes.jsonl.gz');extra=readroutes(dd/'added_native.jsonl.gz');assert not (pool.keys()&extra.keys());pool.update(extra)
        cc=out['cost'][cat];cc.update(added_routes=len(extra),added_steps=sum(t for _,t in extra.values()));rows={};keys=set()
        for q,e in zip(rq,res,strict=True):
            k=q['k'];ky=tuple(q['ky']);b,bt=pool[ky+(-1,)];z,zt=pool[ky+(q['a'],)];y=int(yof(np.array(b),np.array(z),q['g']));h=q['anchor'];s=q['side'];R=rec[k][h];hist=R['y'][s];assert q['root']==ky[0]==e['root'] and R['root']!=ky[0] and k==e['k'] and [b,z]==e['bits'] and y==e['y'] and e['steps']==bt+zt and q['g']==R['goal'] and q['a']==R['a'] and q['historical']==hist
            pred=q['pred'];w=q['w'];u=pred['none'];assert pred['copy']==hist and abs(pred['context']-u-w*(hist-u))<1e-9
            if cat!='calibrate':
                assert abs(w-np.clip(np.array(q['phi'])@params[k]['beta'],0,1))<1e-8 and abs(pred['constant']-u-params[k]['constant']*(hist-u))<1e-9
            t=q['why'];g=out['cases'][cat+'/'+k+'/'+t];g.update(n=1,unchanged=int(y==0),history_exact=int(y==hist),opposite=int(y*hist<0),weight=w,distance=q['distance'],logical_steps=bt+zt,nonzero=int(y!=0))
            for u,v in pred.items():
                g[u+'_sse']+=(v-y)**2;g[u+'_sign_correct']+=int(y*v>1e-12);g[u+'_signed_cross']+=int(y*v < -1e-12)
            if q['pair']>=0:rows[k,q['pair'],t,s]=(q,y,[b,z])
            keys.update([ky+(-1,),ky+(q['a'],)])
        cc.update(unique_case_routes=len(keys),unique_case_steps=sum(pool[z][1] for z in keys))
        for k in K:
            R=gr[k];grp=out['selectors'][cat+'/'+k];grp.update(panels=1,eligible=R['roots'],unfilled_attempts=R['skipped'],anchors_tested=len(R['pairs']))
            if cat=='calibrate':
                rr=[(q,e) for q,e in zip(rq,res) if q['k']==k]
                beta=np.zeros(14);w0=0.
                if rr:
                    phi=np.array([q['phi'] for q,e in rr]);d0=np.array([q['historical']-q['pred']['none'] for q,e in rr]);dy=np.array([e['y']-q['pred']['none'] for q,e in rr]);A=d0[:,None]*phi;beta=np.linalg.solve(A.T@A+4*np.eye(14),A.T@dy);w0=float(np.clip(d0@dy/(4+d0@d0),0,1))
                assert len(rr)==params[k]['n'] and np.allclose(beta,params[k]['beta']) and abs(w0-params[k]['constant'])<1e-10;trialparts[k]={q['root'] for q,e in rr}
            for n,G in enumerate(R['pairs']):
                h=G['anchor'];hist=rec[k][h];h0,h1=hist['y'];outcomes={}
                for t,ids in G['members'].items():
                    (q0,y0,b0),(q1,y1,b1)=rows[k,n,t,0],rows[k,n,t,1];assert q0['anchor']==q1['anchor']==h and ids==[q0['i'],q1['i']] and q0['root']!=q1['root']
                    diff=(h1-h0)*(y1-y0);state=int(np.sign(diff));outcomes[t]=state;z=out['pairs'][cat+'/'+k+'/'+t];z.update(n=1,carry=int(state==1),reverse=int(state==-1),tie=int(not state),exact=int([y0,y1]==hist['y']),equal_nonzero=int(y0==y1 and y0!=0))
                    if cat=='blind':
                        role='carry' if state>0 else 'reverse' if state<0 else 'erased'
                        label=k+'/'+t+'/'+role
                        if label not in examples:examples[label]=dict(source=i,panel=j,anchor=hist,roots=[q0['root'],q1['root']],bits=[b0,b1],actual=[y0,y1],borrow=[q0['w'],q1['w']],pred=[q0['pred'],q1['pred']])
                if cat=='blind':
                    n0=outcomes['near'];n1=outcomes['judged'];grp.update(same_pair=int(G['members']['near']==G['members']['judged']),shared_sides=sum(a==b for a,b in zip(G['members']['near'],G['members']['judged'])),judged_more_aligned=int(n1>n0),judged_less_aligned=int(n1<n0),judged_tied=int(n1==n0))
            if cat!='calibrate':
                t=k+'_';A=dat(dd/'ordinary_feedback.npz');ky=[tuple(v) for v in O[t+'ky']];g=O[t+'g'];b=np.array([pool[key+(-1,)][0] for key in ky]);assert np.array_equal(A[t+'keep_bits'],b);uys={};cmds={}
                if cat=='tryout':assert not(trialparts[k]&{v[0] for v in ky})
                for mode in ('base','copy','constant','context'):
                    a=O[t+mode];z=np.array([pool[key+(int(v),)][0] for key,v in zip(ky,a)]);yy=yof(b,z,g);assert np.array_equal(A[t+mode+'_bits'],z) and np.array_equal(A[t+mode+'_y'],yy);scores(out['actions'][cat+'/'+k+'/'+mode],a,yy);uys[mode]=yy;cmds[mode]=a
                if cat=='tryout':assert ad[k]==(int(uys['context'].sum())>max(0,int(uys['base'].sum())))
                else:
                    lab='context' if ad[k] else 'base';scores(out['actions'][cat+'/'+k+'/selected'],cmds[lab],uys[lab])
                    for aa,bb in [('context','base'),('copy','base'),('constant','base'),('context','constant')]:
                        cross(out['comparisons'][k+'/'+aa+'>'+bb],cmds[aa],cmds[bb],uys[aa],uys[bb])
                    supported=O[t+'nearest']>=0;ww=O[t+'borrow_weight'][supported];grp.update(covered=int(supported.any(1).sum()),case_action_options=int(supported.sum()),ordinary_weight=float(ww.sum()),zero_weight=int((ww==0).sum()),unit_weight=int((ww==1).sum()))
    return dict(**out,examples=examples,cal=params,adopt=ad,anchors={k:len(rec[k]) for k in K},i=i)
def main():
    a=argparse.ArgumentParser();a.add_argument('--wire',action='store_true');w=a.parse_args().wire;orig=E/('wire1' if w else 'run1');x=E/('transfer_wire1' if w else 'transfer1');end=js(x/'exit.json');assert end['complete'];d=x/'report';d.mkdir();cfg=js(orig/'start.json')['cfg'];co={n:defaultdict(Counter) for n in ('cases','pairs','actions','comparisons','selectors','cost')};ad=Counter();anchors=Counter();ex={}
    with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as pool:
        for a in pool.map(once,[(orig,x,i,cfg) for i in cfg['sources']]):
            write(d/f"source_{a['i']}.json",a)
            for nm,grp in co.items():
                for key,z in a[nm].items():grp[key].update(z)
            for k,v in a['examples'].items():ex.setdefault(k,v)
            ad.update({k:int(v) for k,v in a['adopt'].items()});anchors.update(a['anchors'])
    cap=end['cost'];assert sum(v['added_steps'] for v in co['cost'].values())==sum(v for k,v in cap.items() if k.endswith('/new_steps'));write(d/'summary.json',dict(**co,examples=ex,adopt=ad,anchors=anchors))
if __name__=='__main__':main()
