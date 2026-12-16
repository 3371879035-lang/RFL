"""Independent ordinary disturbances for every already-named third-position candidate, including previously poor ones."""
from world453 import *
from readback453 import rd,bodies,digest,unpack as unpack0
from report453 import ci
from concurrent.futures import ProcessPoolExecutor
import gzip,json,sys,time
def one(arg):
    parent,out,i,smoke=arg;phase='smoke_field' if smoke else 'field';src=Source(i,phase,out);items=[];firstcheck=False;count=Counter()
    path=out/f'recheck_{i}.jsonl.gz'
    with gzip.open(path,'xt',encoding='utf8',compresslevel=1) as raw:
        def log(k,vv):raw.write(p.enc([k,vv])+'\n')
        for window,d in enumerate(sorted(parent.glob('field_???'))):
            sh=next(x for x in rd(d/'manifest.json')['shards'] if x['i']==i);rf=d/f'raw_{i}.jsonl.gz';assert digest(rf)==sh['raw']
            jobs=[]
            for idx,r in enumerate(bodies(rf)):
                pre=next(vv for k,vv in r['records'] if k=='before453');m=pre['main']
                pair=[m['riv'],m['fix']]
                if smoke:
                    pair=[next(n for n in pre['ids'] if n>=16),pre['F']]
                elif not any(n>=16 for n in pair):continue
                assert sum(n>=16 for n in pair)==1
                onehundred=next(vv for k,vv in r['records'] if k=='receipt' and vv[0]==100)[2]
                shot=next(vv for k,vv in r['records'] if k=='probe' and vv[0]==101)[1]
                yold=[vv[1] for k,vv in r['records'] if k=='future'] if not smoke else []
                pr0=next(vv for k,vv in r['records'] if k=='nominated453')['new'][0][0][1]
                jobs.append((r['key'],r['src'],r['prior'],pre,onehundred,shot,yold,pr0,pair))
                if smoke:break
            if not jobs:continue
            # Restore the public roots; use the archived features and source rather than re-running the original evidence/learner.
            src.S.st.s.public_sites(src.tag,window)
            archived=d/'world'/str(i)/f'{window:03}_blind'/'public_before.npz'
            with np.load(archived,allow_pickle=False) as zf:
                pp={k:{n[len(k)+1:]:zf[n] for n in zf.files if n.startswith(k+'_')} for k in ('U','T')}
            boards={}
            for k in ('U','T'):
                z=pp[k];b=p.E.old.ev.V.public_rule(z,src.lib[k],src.ip[k])[0]
                args=(src.S,src.cfg,k,z,b,src.tag,window,src.early[k],src.late[k],p.E.Null())
                boards[k]=[p.old.Lab447(law,*args) for law in p.old.P0]
            from readback453 import score
            for key,s,prior,pre,pack,shot,yold,pr0,pair in jobs:
                rt,k,w,i0,h,b=key;F=pre['F'];z=pp[k]
                board=boards[k][p.old.source_law(rt)^b];a=board.start(h);assert a['rt']==rt and a['g']==s['g'] and list(map(bool,a['legal']))==s['early_legal']
                c=src.ag[k].task(z['x'][h],a['b'],a['g'],a['legal'])
                event=dict(h=h,bn=c.st.b,g=c.st.g);j=p.E.Case(board,event,c.base.ep,s['r']);g=p.Plant(j,s,prior['F']);assert g.F==F
                _,p0=unpack(pack);E=Expanded(g,s,p0[F]);assert list(E.ids)==pre['ids']
                if not firstcheck:
                    ref,rr=g.trial(100,[pre['first']]);assert p.enc(compact_receipt(ref,rr))==p.enc(pack)
                    firstcheck=True;count['prefix_binding_replay']+=1
                m=pre['main'];n=next(n for n in pair if n>=16);other=next(vv for vv in pair if vv!=n);sp=pre['spent']+score(shot,F,s['g'])[m['q']][2]
                log('before_new_tapes',dict(key=key,F=F,carry=E.ps[F],new=n,new_program=E.ps[n],old=other,old_program=E.ps[other],paid_question=m['q'],receipts_cost=sp,
                    original_candidate_pair=m['riv'],original_fixed=m['fix'],old_policy_nominee=pr0,archived_source=digest(archived)))
                ids=[F,n,other];seq=[measured(E,t,ids,log,'new_confirmation',count) for t in range(600,604)]
                dec=[];cost=[]
                for act in [n,other]:
                    dg=sum(vv[act][1] for vv in seq) if act!=F else 0
                    dec.append(act if dg>0 else F);cost.append(sp+(sum(vv[act][2] for vv in seq) if act!=F else 0))
                assert max(cost)<=252;log('sealed_new_tapes',[dec,cost])
                fresh=[measured(E,t,ids,log,'new_future',count) for t in range(700,732)]
                ys=np.array([[row[act][1] for row in fresh] for act in [n,other]],'i1')
                oldmean=float(np.mean([score(vv,F,s['g'])[n][1] for vv in yold])) if not smoke else 0.
                items.append(dict(key=key,F=F,n=n,other=other,rule=E.ps[n][-1],prior=oldmean,pred=float(np.array(m['prior_dist'][pair.index(n)])@np.arange(-2,3)) if not smoke else 0.,
                    kept=dec,cost=cost,y=ys.tolist(),confirm=[[row[act][1] for row in seq] for act in [n,other]],old_policy_nominee=pr0))
                log('end_new_tapes',key);count['rechecks']+=1;p.old.clear(board);board.ctrl447.clear()
                if smoke:break
    p.wr(out/f'labels_{i}.json',items);return dict(i=i,count=dict(count),raw=p.dig(path),labels=p.dig(out/f'labels_{i}.json'))
def main(o,d,smoke):
    d.mkdir();(d/'world').mkdir();workers=1 if smoke else 8
    frozen=rd(o/'result.json');p.wr(d/'contract.json',dict(parent=p.dig(o/'result.json'),n=1 if smoke else frozen['mechanism']['named_new_rival'],code=p.dig(Path(__file__)),
        scope=p.dig(HERE/'NEW_LOCATION_RECHECK.md'),confirmation=[600,603],future=[700,731],smoke=smoke))
    start=time.monotonic()
    with ProcessPoolExecutor(workers) as ex:rows=list(ex.map(one,[(o,d,i,smoke) for i in range(workers)]))
    p.wr(d/'shards.json',rows);all0=[v for k in rows for v in rd(d/f"labels_{k['i']}.json")]
    assert len(all0)==(1 if smoke else frozen['mechanism']['named_new_rival']) and len({tuple(v['key']) for v in all0})==len(all0)
    new=np.array([v['n'] for v in all0]);z=np.array([v['y'] for v in all0]);M=z.mean(2);rt=np.array([v['key'][0] for v in all0]);prev=np.array([v['prior'] for v in all0]);fc=np.array([v['pred'] for v in all0])
    ids=np.array([[v['n'],v['other']] for v in all0]);F=np.array([v['F'] for v in all0]);kept=np.array([v['kept'] for v in all0])!=F[:,None];cost=np.array([v['cost'] for v in all0]);delta=M[:,0]-M[:,1];yj=M*kept;J=(1-cost/252)*yj
    def counts(x):return [int(sum(x>0)),int(sum(x==0)),int(sum(x<0))]
    def group(mask):
        if not mask.any():return dict(n=0)
        d={}
        for k,name in enumerate(('new','old_rival')):
            acc=mask&kept[:,k];d[name]=dict(raw_future=counts(M[mask,k]),kept=int(sum(acc)),kept_future=counts(M[acc,k]),not_kept_but_positive=int(sum(mask&~kept[:,k]&(M[:,k]>0))))
        return dict(n=int(sum(mask)),roots=len(set(rt[mask])),**d,head_to_head_raw=counts(delta[mask]),deployed_future_delta=ci((yj[:,0]-yj[:,1])[mask],rt[mask]),
           deployed_J_delta1000=ci((1000*(J[:,0]-J[:,1]))[mask],rt[mask]),predicted_new_positive=int(sum(mask&(fc>0))))
    out=dict(n=len(all0),roots=len(set(rt)),seconds=time.monotonic()-start,all=group(np.ones(len(rt),bool)),initial_future_positive=group(prev>0),
      initial_future_zero=group(prev==0),initial_future_negative=group(prev<0),new_verified_and_positive_both_panels=int(sum(kept[:,0]&(M[:,0]>0)&(prev>0))),
      pure_model_original_nominated_new=int(sum([v['old_policy_nominee']==v['n'] for v in all0])),first_repeatable_example=next((v for v in all0 if v['prior']>0 and v['kept'][0]!=v['F'] and np.mean(v['y'][0])>0),None))
    p.wr(d/'recheck.json',out);print(p.enc(out))
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),'--smoke' in sys.argv)
