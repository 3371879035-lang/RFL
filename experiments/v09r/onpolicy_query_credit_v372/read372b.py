"""Read the new paid receipts and recover coefficients/adoption without invoking the environment."""
from pathlib import Path
import json,gzip,csv
import numpy as np
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;R=E/'run2';O=R/'report'
def read(p):return json.loads(p.read_bytes())
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def load(p):
    with np.load(p) as f:return dict(f)
C=read(E/'contract.json');K=C['histories'];AR=['active','uniform']
def signed(a,b,g):return np.where((a&~b)!=0,-1,(g&b&~a)!=0).astype(int)
def worker(i):
    root=R/str(i);rows=[];tots=defaultdict(Counter);grams={};sums={};current={};co=Counter();final=Counter();seen=set();witnesses=[];allocation=[]
    for k in K:
        for a in AR:
            key=k+'_'+a;grams[key]=np.zeros((2,2));sums[key]=np.zeros(2);current[key]=np.zeros(2)
    for b in range(C['waves']+1):
        phases=['blind'] if b==C['waves'] else ['field','practice','trial']
        for ph in phases:
            d=root/f'{b:02}_{ph}';meta=read(d/'done.json');cost=meta['physical'];(final if ph=='blind' else co).update(cost);data=meta['metrics']
            if ph=='practice' or ph=='blind':
                f=load(d/'forecast.npz');out=load(d/'terminal.npz');z=load(d/'decided.npz');n=len(f['root']);rr=out['rows'];y=np.zeros(n,int)
                y[rr]=signed(out['z0'],out['z1'],f['goal'][rr]);assert np.array_equal(y[rr],out['y']);keys=set(map(int,f['root'][rr]));assert not (seen&keys) and len(keys)==len(rr);seen|=keys
                if ph=='blind':
                    survey=load(d/'audit_only.npz')['notice'];assert np.all((z['notice']<0)|(z['notice']==survey));expect=np.column_stack([out['z0'],out['z1']]);actual=np.full_like(expect,-1);ix={int(r):j for j,r in enumerate(f['root'])}
                    with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as stream:
                        for line in stream:
                            t=json.loads(line)
                            if t['ev']=='path' and t['r'] in ix:
                                j=ix[t['r']];pos=int(t['slot'] is not None);assert actual[j,pos]==-1;actual[j,pos]=t['z']
                    assert np.array_equal(actual,expect)
            preds={}
            for k in K:
                if ph in ('practice','blind'):
                    xn=np.column_stack((np.ones(n),f[k+'_conditional']));a0=f[k+'_a0'];zscore=f[k+'_b']
                if ph=='practice':
                    assert np.all(np.isin(np.flatnonzero(f[k+'_active_ask']|f[k+'_uniform_ask']),rr));assert np.all(~f[k+'_intended']|f[k+'_active_ask'])
                    for start in range(0,n,C['slate']):
                        sl=slice(start,start+C['slate']);q=f[k+'_active_ask'][sl];u=f[k+'_uniform_ask'][sl];v=f[k+'_intended'][sl]
                        assert q.sum()==u.sum()==v.sum()+1
                for a in AR:
                    key=k+'_'+a
                    if ph in ('practice','blind'):
                        ask=f[key+'_ask'];after=z[key];g=zscore*np.clip(xn[:,1]+xn@current[key],-1,1)
                        assert np.allclose(g,f[key+'_value'],atol=1e-12)
                        assert (z['notice'][ask]>=3).all() and np.array_equal(after[~ask],a0[~ask])
                        on=after!=a0;dlt=(after.astype(int)-a0.astype(int))*y;assert np.all(~on|ask)
                        assert np.array_equal(after[ask],f[k+'_a'][np.flatnonzero(ask),z['notice'][ask]-3])
                        assert int(dlt.sum())==data[key]['net'] and int(ask.sum())==data[key]['reads']
                    if ph=='practice':
                        x=xn[on];grams[key]+=x.T@x;sums[key]+=x.T@(dlt[on]-x[:,1]);preds[key]=np.linalg.solve(np.eye(2)*C['regularization']+grams[key],sums[key])
                        assert np.allclose(preds[key],data[key]['proposed'],atol=1e-10);vv=f[k+'_intended']
                        tots[k+'/'+a+'/practice'].update(reads=int(ask.sum()),switch=int(on.sum()),better=int((dlt>0).sum()),worse=int((dlt<0).sum()),in_own_active_slate=int((ask&vv).sum()))
                    elif ph=='trial':
                        ch=read(root/f'{b:02}_adopt.json')[key];dlt=data[key+'_new']['ticks']-data[key]['ticks'];assert np.allclose(current[key],ch['prior']) and ch['delta']==dlt
                        assert np.allclose(ch['kept'],ch['proposed'] if dlt>0 else current[key]);assert np.allclose(ch['proposed'],np.linalg.solve(np.eye(2)*C['regularization']+grams[key],sums[key]))
                        current[key]=np.asarray(ch['kept']);tots[k+'/'+a+'/adoption'].update(retained=int(dlt>0),trials=1)
                if ph in ('field','blind'):
                    for a in ('inherited','active','uniform','never','active_random_deploy','uniform_random_deploy','active_new','uniform_new'):
                        m=data[k+'_'+a];q=tots[k+'/'+a+'/'+ph];q.update(m);q.update(ordinary=cost['opened'],eligible=meta['eligible'])
                        rows.append(dict(source=i,wave=b,phase=ph,k=k,rule=a,**m))
                    if ph=='blind':
                        dy=(f[k+'_a'][np.arange(n),survey-3].astype(int)-a0.astype(int))*y
                        for a in ('active','uniform','inherited'):
                            ask=f[k+'_'+a+'_ask'];matches={}
                            for alt in ('active','uniform','inherited'):
                                val=f[k+'_'+alt+'_value'];m=np.zeros(n,bool)
                                for st in range(0,n,C['slate']):
                                    sl=slice(st,st+C['slate']);o=np.lexsort((f['coin'][sl],-val[sl]));m[st+o[:int(ask[sl].sum())]]=True
                                matches[alt]=int(dy[m].sum())
                            rand=sum(int(ask[st:st+C['slate']].sum())*float(dy[st:st+C['slate']].mean()) for st in range(0,n,C['slate']))
                            allocation.append(dict(source=i,k=k,matched_to=a,reads=int(ask.sum()),actually_achieved=int(dy[ask].sum()),random_exact=rand,**matches))
                        for sign in (1,-1):
                            q=f[k+'_active_ask'];old=f[k+'_inherited_ask'];d=(z[k+'_active'].astype(int)-z[k+'_inherited'].astype(int))*y
                            js=np.flatnonzero((q!=old)&(d==sign))
                            if len(js):
                                j=int(js[0]);witnesses.append(dict(source=i,k=k,gain=sign,root=int(f['root'][j]),old_ask=int(old[j]),now_ask=int(q[j]),old_g=float(f[k+'_inherited_value'][j]),new_g=float(f[k+'_active_value'][j]),actually_read=int(z['notice'][j]),inherited_action=int(z[k+'_inherited'][j]),new_action=int(z[k+'_active'][j]),both_outcomes=[int(out['z0'][j]),int(out['z1'][j])]))
    return rows,tots,co,final,witnesses,allocation
def csvout(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    res=read(R/'exit.json');assert res['complete'];O.mkdir();rows=[];tot=defaultdict(Counter);co=Counter();fin=Counter();wit=[];alloc=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for a,z,c,f,w,al in pool.map(worker,C['sources']):
            rows+=a;co.update(c);fin.update(f);wit+=w;alloc+=al
            for k,v in z.items():tot[k].update(v)
    assert co==Counter(res['train']) and fin==Counter(res['blind'])
    csvout(O/'curves.csv',rows);csvout(O/'same_count_allocation.csv',alloc);aa=defaultdict(Counter)
    for row in alloc:aa[row['k']+'/'+row['matched_to']].update({k:v for k,v in row.items() if k not in ('source','k','matched_to')})
    save(O/'summary.json',dict(complete=True,totals=tot,allocation=aa,witnesses=wit,train_physical=co,final_physical=fin,wall_including_init_and_blind=res['wall_including_init_and_blind']))
if __name__=='__main__':main()
