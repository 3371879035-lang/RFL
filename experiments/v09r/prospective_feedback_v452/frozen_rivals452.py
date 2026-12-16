"""Supplemental no-update prediction test. Rival identities and the paid query are fixed by the final actor before observation."""
from model452 import *
from practice452 import pairs_and_models
from readback452 import states,sha,rd
from report452 import ci
from arena449 import unpack
from collections import Counter
import argparse
def main(o):
    ev=[json.loads(e) for e in (o/'events.jsonl').read_text('utf8').splitlines()]
    mids=[x for x in ev if x['phase']=='actor' and x.get('seconds',0)>=900]
    ck=[('initial',o/'ck'/'initial.pt',0.)]
    if mids:ck.append(('intermediate',o/'ck'/('actor_%03d.pt'%(mids[0]['windows']-1)),mids[0]['seconds']))
    ck.append(('final',o/'ck'/'actor_final.pt',rd(o/'actor_done.json')['seconds']))
    nets={k:actor_load(path) for k,path,s in ck};hashes={k:dict(seconds=s,sha=sha(path)) for k,path,s in ck}
    vals={k:[] for k in nets};observed=[];ag,base,oldnet,px=pairs_and_models()
    for f in sorted(o.glob('field_*')):
        if not f.is_dir():continue
        for sh in rd(f/'manifest.json')['shards']:
            path=f/f"raw_{sh['i']}.jsonl.gz";assert sha(path)==sh['raw']
            with np.load(f/sh['file'],allow_pickle=False) as z:
                if 'root' not in z: continue
                roots=z['root'];meta=z['meta'];fc=z['fore']
            for ir,r in enumerate(states(path)):
                pub=r['pub'];sr=r['src'];F=pub['F'];X=np.asarray(pub['X'],'f4');A=np.asarray(pub['A'],'f4');first=pub['first']
                H=ag.begin(X,A,F,pub['valid']);dummy=lambda *args:None;D=p.Desk(None,H,(X-ag.bank['mx'])/ag.bank['sx'],A,dummy,Counter())
                ref,rr=unpack(r['receipts'][100,first]);d=p.dy(ref,rr,sr['g'],F,first);process=p.process(rr[F],rr[first],sr['r']);c=p.price(ref,rr,F,first)
                D.memo[100,first]=(d,process,c);P=K.Policy(D,base,oldnet,px,dummy)
                symbol=H.symbol(process,d);st=(H.update(H.w,first,symbol,'full'),c,((first,symbol,d,'full',c),))
                x,a0,F,prior,valid=context(P,st)
                _,q,_,_,_,fixed,rival,s,_,_=map(int,meta[ir]);assert q==r['pre']['top'] and fixed==r['pre']['fixed'][q] and rival==r['pre']['rival'][q]
                observed.append([roots[ir],fc[ir,8]])
                for k,net in nets.items():
                    pi,d,_,_=net.all(x,a0,prior);v=d[q,:,rival]-d[q,:,fixed];c=float(v[s]);m=float(pi[q]@v);prob=float(pi[q,s]);vals[k].append([c,m,prob])
                    if k=='final':assert np.allclose([c,m,prob],[fc[ir,6],fc[ir,7],fc[ir,4]],rtol=2e-5,atol=2e-8)
    obs=np.asarray(observed);rt=obs[:,0].astype('i8');t=obs[:,1];out={}
    for k,v in vals.items():
        a,m,pobs=np.array(v).T;cc=(a-t)**2;mc=(m-t)**2
        out[k]=dict(conditional_mse=ci(cc,rt),marginal_mse=ci(mc,rt),marginal_minus_conditional=ci(mc-cc,rt),
                    observation_nll=ci(-np.log(pobs.clip(1e-150)),rt),conditional_sign_correct_on_nonzero=int(np.sum((t!=0)&(np.sign(a)==np.sign(t)))),
                    raw_conditional_rmse=float(np.sqrt(cc.mean())))
    a=np.array(vals['initial'])[:,0];b=np.array(vals['final'])[:,0]
    result=dict(checkpoints=hashes,cases=len(rt),nonzero=int(sum(t!=0)),metrics=out,zero_forecast_mse=ci(t*t,rt),initial_minus_final_conditional_squared_error=ci((a-t)**2-(b-t)**2,rt),
                limitation='All checkpoints evaluated on same paid observations, queries and rival pairs chosen by final actor; not independent policies or fresh training. Added prediction diagnostic, not the primary comparison.')
    with (o/'frozen_rival_readback.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(out),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);main(a.parse_args().folder.resolve())
