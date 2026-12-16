from common366 import *
import csv,json
from collections import defaultdict
from analyze361b import check_path,desc,effect

def extract(i,receipts):
    with np.load(B.back.RE/f'{i}_teachA.npz') as z: # the old teaching split only
        x=z['desc'][:,:36];u=z['u'].astype(int);ids=z['root'];g=z['goal'];a=z['z0'];b=z['z1']
        assert np.array_equal(u,np.where(a&~b,-1,((~a&b&g)!=0).astype(int))) and len(set(ids))==len(ids)
    xx=[];uu=[];roots=[];bound={};book={};loc={};ng=0
    with gzip.open(old.EV/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            if '"ph":"ask"' not in ln[:100]:continue
            if not ln.startswith(('{"ev":"open"','{"ev":"arrive"','{"ev":"pre"','{"ev":"path"')):continue
            r=json.loads(ln);ev=r['ev']
            if ev=='open':book=dict(r,index={z:j for j,z in enumerate(r['ids'])});loc={}
            elif ev=='arrive':book['arrival']=r
            elif ev=='pre':
                js=np.flatnonzero(np.array(book['arrival']['cohort'])>=0);off=r['offer'];go=np.array(book['goal'])[js]
                assert [book['ids'][j] for j in js]==r['ids']
                feat=desc(r,book,js,np.array(r['q0']),np.array(r['pre']),np.zeros(len(js)))[:,:36]
                loc={rid:(j,feat[j],go[j],off[j]) for j,rid in enumerate(r['ids'])};pair={}
            else:
                rid=r['r'];j,feature,goal,of=loc[rid];ix=book['index'][rid]
                p=pair.setdefault(rid,{})
                if r['slot'] is None:p.clear()
                key=check_path(r,book['op'][ix],book['arrival']['obs'][ix],p);p[key]=r
                if key is None:continue
                assert key==(1,of);z0=p[None]['z'];z1=r['z'];yi=effect(z0,z1,int(goal))
                assert receipts[rid]==(z0,z1,yi)
                if rid in bound:assert bound[rid]==(z0,z1,yi);continue
                bound[rid]=(z0,z1,yi);xx.append(feature.copy());uu.append(yi);roots.append(rid)
    assert set(bound)==set(receipts) and not set(roots).intersection(ids)
    out=dict(x=np.vstack((x,xx)).astype('f'),u=np.r_[u,uu].astype('i1'),root=np.r_[ids,roots],source=np.full(len(ids)+len(roots),i),
             course=np.r_[np.zeros(len(ids),dtype='i1'),np.ones(len(roots),dtype='i1')])
    np.savez_compressed(FIT/f'{i}_facts.npz',**out)
    return dict(source=i,teachA=len(ids),ask=len(roots),labels=np.bincount(out['u']+1,minlength=3).tolist())
def train(i):
    B.setup_cpu();torch.manual_seed(C['model_seed']+i)
    rows=[rd(FIT/f'{k}_facts.npz') for k in C['sources'] if k!=i]
    x=torch.tensor(np.concatenate([r['x'] for r in rows]));u=torch.tensor(np.concatenate([r['u'] for r in rows]))
    model=Consequence()
    with torch.no_grad():
        model.center.copy_(x.mean(0));s=x.std(0,unbiased=False);model.scale.copy_(torch.where(s>1e-6,s,1.))
    optim=torch.optim.AdamW(model.parameters(),lr=C['lr'],weight_decay=C['weight_decay'])
    g=torch.Generator().manual_seed(C['model_seed']+i*13);loss=[];steps=0
    for ep in range(C['epochs']):
        idx=torch.randperm(len(x),generator=g);num=0.
        for j in idx.split(C['batch']):
            optim.zero_grad();v=model.loss(x[j],u[j]);v.backward();optim.step()
            num+=float(v.detach())*len(j);steps+=1
        loss.append(num/len(x))
    model.eval();torch.save(model.state_dict(),FIT/f'{i}.pt')
    own=rd(FIT/f'{i}_facts.npz');m,mu=model.forecast(own['x']);yy=own['u'];rate=float((u!=0).float().mean())
    info=dict(held_source=i,training_sources=[k for k in C['sources'] if k!=i],rows=len(x),steps=steps,epochs=len(loss),
              params=sum(p.numel() for p in model.parameters()),loss=loss,train_prevalence=rate,
              old_held_n=len(yy),held_brier=float(np.mean((m-(yy!=0))**2)),held_constant_brier=float(np.mean((rate-(yy!=0))**2)))
    save(FIT/f'{i}_fit.json',info);return info
def main():
    assert read(PRE/'report/account.json')['complete'] and read(B.back.RE/'exit.json')['complete'];R.mkdir();FIT.mkdir();st=time.monotonic()
    inp=[Path(__file__),E/'MODEL.md',E/'contract.json',ROOT/'src/rfl_consequential_disagreement_v366/__init__.py',PRE/'report/q.csv',PRE/'report/account.json',
         *(old.EV/f'{i}.jsonl.gz' for i in C['sources']),*(B.back.RE/f'{i}_teachA.npz' for i in C['sources'])]
    save(FIT/'start.json',dict(pins=B.pin(inp)));books=defaultdict(dict)
    with (PRE/'report/q.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            i,j=int(r['source']),int(r['root']);v=tuple(int(r[k]) for k in ('base','request','u'))
            assert books[i].setdefault(j,v)==v
    with ProcessPoolExecutor(max_workers=C['fit_workers']) as ex:
        facts=list(ex.map(extract,C['sources'],[books[i] for i in C['sources']]));print('bound actual facts',facts,flush=True)
        fits=list(ex.map(train,C['sources']))
    save(FIT/'exit.json',dict(complete=True,facts=facts,fits=[{k:v for k,v in fit.items() if k!='loss'} for fit in fits],seconds=time.monotonic()-st))
    print('fit complete',sum(v['steps'] for v in fits),'optimization steps',flush=True)
if __name__=='__main__':main()
