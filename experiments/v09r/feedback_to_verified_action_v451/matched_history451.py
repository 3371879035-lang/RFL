"""Same paid history, different frozen weights. No simulation, optimization, or look-ahead."""
from model451 import *
from readback451 import rawstream,read,sha,blindfolders
from arena449 import unpack
from collections import Counter
import argparse,json
def zero(*args):pass
def run(o,field):
    contract=read(o/'contract.json');tr=read(o/'training.json');rules=read(field/'result.json')
    assert sha(o/'ck'/'final.pt')==tr['sha256']
    events=[json.loads(e) for e in (o/'events.jsonl').read_text('utf8').splitlines()]
    mids=[e for e in events if e['phase']=='training' and e.get('seconds',0)>=900]
    picks=[('start',o/'ck'/'initial.pt',0.)]
    if mids:picks.append(('mid',o/'ck'/mids[0]['checkpoint'],mids[0]['seconds']))
    picks.append(('final',o/'ck'/'final.pt',tr['seconds']))
    models={};info={}
    for key,path,s in picks:
        ck=torch.load(path,map_location='cpu',weights_only=True);m=Net();m.load_state_dict(ck['model']);m.eval()
        models[key]=(m,ck['price']);info[key]=dict(steps=ck['steps'],seconds=s,model=sha(path))
    old=p.load_value(OLD,279);agent=p.Agent('learned');ct={key:Counter() for key in models}
    paired=Counter();cases=0;paidcases=0;zg=Counter()
    def advance(H,v,b,seq,q,sym,d,c,mask):
        route='unread' if mask else 'full'
        return (H.update(v,q,sym,route),b+c,seq+((q,-1 if mask else sym,0 if mask else d,route,c),))
    for folder in blindfolders(o,field):
        for sh in read(folder/'manifest.json'):
            path=folder/f"raw_{sh['i']}.jsonl.gz";assert sha(path)==sh['raw']
            for r in rawstream(path):
                cases+=1
                rt,branch,F,X,A,legal=r['public'];X=np.asarray(X,'f4');A=np.asarray(A,'f4')
                rows,ev,fc=r['sealed'];(real,_),qs=rows['full'];(masked,_),mq=rows['same_questions_masked'];assert qs==mq
                paidcases+=bool(qs);H=agent.begin(X,A,F,legal);D=p.Desk(None,H,(X-agent.bank['mx'])/agent.bank['sx'],A,zero,Counter())
                states=[(H.w,0,())];masks=[(H.w,0,())]
                for j,q in enumerate(qs):
                    t=100+j;sr=r['src'];base,rr=unpack(r['receipt'][t,q]);d=p.dy(base,rr,sr['g'],F,q);proc=p.process(rr[F],rr[q],sr['r']);c=p.price(base,rr,F,q)
                    D.memo[t,q]=(d,proc,c);sym=H.symbol(proc,d)
                    states.append(advance(H,*states[-1],q,sym,d,c,False));masks.append(advance(H,*masks[-1],q,sym,d,c,True))
                output={}
                for tag,(net,price) in models.items():
                    P=Policy(D,old,net,price,zero);a=P.view(states[-1])['nom'];b=P.view(masks[-1])['nom']
                    x=y=-1
                    if qs:
                        x=P.question(states[1],'full')[0];y=P.question(masks[1],'full')[0]
                        C=ct[tag];C['purchased_histories']+=1;C['different_final_nominee_full_vs_mask']+=int(a!=b)
                        C['ask2_if_read']+=int(x>=0);C['ask2_if_mask']+=int(y>=0)
                        C['whether_ask2_flips']+=int((x>=0)!=(y>=0));C['both_ask2']+=int(x>=0 and y>=0)
                        C['which_question_diff_if_both']+=int(x>=0 and y>=0 and x!=y)
                    output[tag]=(a,b,x,y)
                    if tag=='final':
                        assert a==real[0] and b==masked[0] and (x,y)==(ev[1],ev[2])
                    if tag=='start':zg['initial_matches_old_full_nominee']+=int(a==rows['same_questions_old_nom'][0][0][0])
                if qs:
                    a,b,x,y=output['start'];c,d,u,v=output['final'];paired['same_public_masked_pred_but_changed_full_pred']+=int(b==d and a!=c)
                    paired['initial_same_final_sensitive']+=int(a==b and c!=d);paired['initial_sensitive_final_same']+=int(a!=b and c==d)
                    paired['both_sensitive']+=int(a!=b and c!=d);paired['neither_sensitive']+=int(a==b and c==d)
                    paired['same_history_full_nominee_drift']+=int(a!=c)
    assert cases==rules['cases'] and paidcases==rules['receipt']['active']
    res=dict(cases=cases,paidcases=paidcases,checkpoints=info,by_checkpoint=ct,paired_on_paid=paired,sanity=zg,scope='Conditional same-history prediction replay on final-policy trajectories, not new episodes or independent performance of earlier models.')
    with (field/'matched_history.json').open('x',encoding='utf8') as f:json.dump(res,f,ensure_ascii=False,indent=2)
    print(json.dumps(res['by_checkpoint']),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);a.add_argument('--field',type=Path);v=a.parse_args();run(v.folder.resolve(),(v.field or v.folder).resolve())
