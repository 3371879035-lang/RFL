"""Isolate same-case receipt correlation at equal experience. Read only acquired training shards, never field."""
from train453 import data,cat,weights,trainstep,load,save,tf,torch,np,p,R,NY,SEED,Path,time
import json,hashlib,sys
def marginal_step(net,opt,z,rng,ww):
    ids=rng.choice(len(ww),32,replace=True,p=ww)
    h,x,lp,qx,s,mask,cnt,cost,oldF=[z[k][ids] for k in ('h','x','lp','qx','sym','m','cnt','fee','anchor')]
    x=np.concatenate([qx[:,None],x],axis=1);lp=np.concatenate([np.zeros((len(ids),1,5),'f4'),lp],axis=1)
    logw,ol,yl,cp=net.atoms(tf(h),tf(x),tf(lp));obs=torch.as_tensor(s,dtype=torch.long);ii=torch.arange(len(ids))
    lo=ol[:,0].transpose(1,2)[ii[:,None],obs]
    seq=-torch.logsumexp(logw[:,None,:]+lo,-1).mean(1)
    posterior=(logw[:,None,:]+lo).log_softmax(-1)
    without=torch.logsumexp(logw[:,None,:,None]+yl[:,1:],2);after=torch.logsumexp(posterior[:,:,None,:,None]+yl[:,None,1:],3)
    hist=tf(cnt)/NY;valid=tf(mask & ~oldF);den=valid.sum(1).clamp_min(1)
    ce0=(-(hist*without).sum(-1)*valid).sum(1)/den;ce1=(-(hist[:,None]*after).sum(-1).mean(1)*valid).sum(1)/den
    err=(((cp[:,1:]-tf(cost))/42).square()*valid).sum(1)/den
    loss=(.55*seq+.5*ce0+.5*ce1+.3*err).mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step();return float(loss.detach())
def main(o,out,live=False):
    out.mkdir();torch.manual_seed(SEED);init=o/'ck'/'initial.pt'
    shadow=load(init);replay=load(init);sr=np.random.default_rng(SEED);rr=np.random.default_rng(SEED)
    opt=lambda net:torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.0003)
    os0,or0=opt(shadow),opt(replay);n=0;w=0;held=[];events=[];start=time.monotonic();compute=0.
    while True:
        d=o/f'train_{w:03}';f=d/'manifest.json'
        if not f.exists():
            if (o/'train_done.json').exists():break
            if not live or p.rd(o/'status.json')['phase']=='failed':raise RuntimeError('training manifest unavailable')
            time.sleep(8);continue
        t=time.monotonic();m=p.rd(f);x=data(d,m['shards']);end=m['steps'];ls=[]
        if x:
            held.append(x);z=cat(held);probs=weights(z);replay.train();shadow.train()
            for step in range(n,end):
                trainstep(replay,or0,z,rr,probs);ls.append(marginal_step(shadow,os0,z,sr,probs))
            expected=torch.load(o/'ck'/f'w{w:03}.pt',map_location='cpu',weights_only=True)['model']
            err=max((v-expected[k]).abs().max().item() for k,v in replay.state_dict().items())
            assert err<2e-7,(w,err)
        else:err=0.;assert n==end
        events.append(dict(window=w,updates=end-n,n=end,max_abs_replay_error=err,shadow_loss=np.mean(ls) if ls else None,manifest=p.dig(f)));w+=1;n=end;compute+=time.monotonic()-t
        with (out/'events.jsonl').open('a',encoding='utf8') as g:g.write(p.enc(events[-1])+'\n')
    assert n==p.rd(o/'train_done.json')['optimizer_steps'];save(out/'marginal_final.pt',shadow.eval(),n)
    rec=dict(steps=n,seconds_computing_both_fits=compute,parent=p.dig(o/'ck'/'final.pt'),initial=p.dig(init),shadow=p.dig(out/'marginal_final.pt'),training_windows=w,
        maximum_abs_replay_parameter_error=max(e['max_abs_replay_error'] for e in events),scope='same-data marginal-likelihood ablation, exploratory data selected by parent actor')
    p.wr(out/'done.json',rec);print(p.enc(rec),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),'--live' in sys.argv)
