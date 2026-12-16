from arena370 import *
import multiprocessing as mp
import json
def fit(kind,d,init):
    return model.learn(kind,d['f'],d['l'],d['y'],d['w'],init[1],C['ridge'])
class Continuous(Arena):
    def initialize(self):
        b0=C['history_bout'];self.H=rd(prev.LAST/f'{self.i}_{b0}_weights.npz');self.support=rd(HIST/f'{self.i}_{b0}_support.npz')
        _,old=prev.original(self.i,b0);self.original={};self.data={};self.policy={};stats={}
        for k in K:
            o=old[k];f=np.column_stack((np.ones(len(o['h'])),(o['h'][:,1:]-self.H['center'])/self.H['radius']))
            d=dict(f=f,l=o['l']+o['h']@self.H[k][0],y=1+(1-2*o['orig'].astype(int))*o['u'],w=o['w'],root=np.array(o['roots']))
            self.original[k]=d;I=model.initial();J,sj=fit(1,d,I);F,sf=fit(2,d,I);stats[k]=dict(joint=sj,factor=sf,count=len(d['y']))
            for m in METHOD:
                self.data[k,m]=d;self.policy[k,m]=dict(portfolio=I,joint=I,factor=I,wave=I,reset=I,newJ=J,newF=F,newW=F)
        save(R/f'{self.i}_init.json',stats);self.snap(-1,'ready')
    def snap(self,b,name):
        np.savez_compressed(R/f'{self.i}_{b}_{name}.npz',**{k+'_'+m+'_'+n:model.encode(v) for (k,m),d in self.policy.items() for n,v in d.items()})
    def ordinary(self,ph,b):
        P=self.frame(ph,b);M={};capture={}
        for k in K:
            base=P['base'][k];feat=P['feat'];probs=[model.pred(feat,base,model.initial())]
            for m in METHOD:probs.extend(model.pred(feat,base,self.policy[k,m][n]) for n in TYPES)
            arr=np.stack(probs,axis=1);M[k]=P['orig'][:,None]^(P['ok'][:,None]&(arr[:,:,2]>arr[:,:,0]))
            # Paired outcomes permit proper scoring for every eligible task. Store predictions before branch results.
            capture[k]=arr[P['ok']]
        np.savez_compressed(R/f'{self.i}_{b}_{ph}_predict.npz',**capture)
        log(self.f,'ordinary_seal',ph=ph,bout=b);pa,u,ex=self.measure(ph,dict(P,M=M))
        sc=prior.old.score(M,pa,u);log(self.f,'ordinary_end',ph=ph,bout=b,scores=sc);self.free(P);return sc,ex
    def draw_and_learn(self,b):
        P=self.frame('ask',b);boxes={k:ballots(P,self.i,b,k) for k in K};cache={};receipts={(k,m):dict(j=[],y=[],w=[]) for k in K for m in METHOD};stats={}
        for t in range(C['questions']):
            wants={};shown={}
            for (k,m),state in self.policy.items():
                ballots_,coins=boxes[k];ix=ballots_[t]
                ps=np.stack([model.pred(P['feat'][ix],P['base'][k][ix],state[name]) for name in ('portfolio','newJ','newF')],axis=1)
                jj,q,full,dr=model.ask(ps,m,float(coins[t]));j=int(ix[jj]);wants[k,m]=(j,1/(len(ix)*q))
                shown[k+'/'+m]=dict(j=j,root=P['roots'][j],q=q,size=len(ix),coin=float(coins[t]),expert=ps[jj].tolist(),joint=full,direction=dr)
            log(self.f,'predict',bout=b,t=t,shown=shown);fresh=sorted({j for j,w in wants.values()}-cache.keys())
            for j in fresh:cache[j]=self.paired('ask',P,j)
            confirmed={}
            for key,(j,w) in wants.items():
                u,n0,n1,z0,z1=cache[j];y=1+(1-2*int(P['orig'][j]))*u;rc=receipts[key];rc['j'].append(j);rc['y'].append(y);rc['w'].append(w)
                confirmed['/'.join(key)]=dict(j=j,raw0=z0,raw1=z1,y=y,plus=n0+n1-1)
            log(self.f,'answer',bout=b,t=t,fresh=fresh,receipt=confirmed)
            if t+1 in (C['half'],C['questions']):
                peak=0.
                for (k,m),rc in receipts.items():
                    s=self.policy[k,m];ix=rc['j'];d=dict(f=P['feat'][ix],l=P['base'][k][ix],y=np.array(rc['y']),w=np.array(rc['w']),root=np.asarray(P['roots'])[ix])
                    assert len(ix)==len(set(ix));prevdata=self.data[k,m];dall=extend(prevdata,d);assert len(np.unique(dall['root']))==len(dall['y'])
                    sj,zj=fit(1,dall,s['newJ']);sf,zf=fit(2,dall,s['newF']);s.update(newJ=sj,newF=sf);entry=dict(total=len(dall['y']),joint=zj,factor=zf)
                    if t+1==C['questions']:
                        sw,zw=fit(2,extend(self.original[k],d),s['newW']);s['newW']=sw;self.data[k,m]=dall;entry['wave_only']=zw
                        np.savez_compressed(R/f'{self.i}_{b}_{k}_{m}_paid.npz',**d)
                    stats[k+'/'+m]=entry;peak=max(peak,zj['maxgrad'],zf['maxgrad'])
                name='mid' if t+1==C['half'] else 'proposed';self.snap(b,name)
                log(self.f,'learn',bout=b,completed=t+1,stats=stats)
        self.free(P);return len(cache),len(P['ids'])-len(cache)
    def wave(self,b):
        self.snap(b,'entry');oldsteps=Counter(self.cost)
        with gzip.open(R/f'{self.i}_{b}_training.jsonl.gz','xt',compresslevel=1,encoding='utf8') as stream:
            self.f=stream;log(stream,'start',i=self.i,bout=b,seed=self.seed,n={k+'/'+m:len(d['y']) for (k,m),d in self.data.items()})
            _,ex1=self.ordinary('field',b);n,ex2=self.draw_and_learn(b);sc,ex3=self.ordinary('trial',b);take={}
            for (k,m),st in self.policy.items():
                def ix(name):return 0 if name=='I' else LABEL.index(m+'/'+name)
                opts=dict(portfolio=['portfolio','newJ','newF'],joint=['joint','newJ'],factor=['factor','newF'],wave=['wave','newW'],reset=['I','newW'])
                cc={name:max(op,key=lambda z:sc[k][ix(z)]) for name,op in opts.items()}
                for name,choice in cc.items():st[name]=model.initial() if choice=='I' else st[choice]
                take[k+'/'+m]=cc
            self.snap(b,'retained');log(stream,'retain',bout=b,choice=take)
            ct=Counter(self.cost)-oldsteps;ct.update(prefix_only_steps=ex1+ex2+ex3,unique_inquiry_pairs=n,physical_steps=ct['steps']+ex1+ex2+ex3)
            log(stream,'end',cost=dict(ct))
        save(R/f'{self.i}_{b}_cost.json',dict(ct));return dict(ct)
    def blind(self,b):
        old=Counter(self.cost);self.snap(b,'final')
        with gzip.open(R/f'{self.i}_{b}_final.jsonl.gz','xt',compresslevel=1,encoding='utf8') as stream:
            self.f=stream;log(stream,'final_start',i=self.i,bout=b);_,ex=self.ordinary('blind',b);ct=Counter(self.cost)-old;ct.update(prefix_only_steps=ex,physical_steps=ct['steps']+ex);log(stream,'end',cost=dict(ct))
        save(R/f'{self.i}_final.json',dict(ct));return dict(ct)
def child(i,conn):
    try:
        B.setup_cpu();s=Continuous(i,io.StringIO());s.initialize();conn.send(('ready',i))
        while True:
            command,b=conn.recv()
            if command=='train':cc=s.wave(b);conn.send(('trained',cc))
            else:assert command=='blind';cc=s.blind(b);conn.send(('complete',cc));break
    except Exception:
        why=traceback.format_exc();(R/f'{i}_failure.txt').write_text(why,encoding='utf8');conn.send(('failed',why));raise
    finally:conn.close()
def main():
    assert read(prev.R/'report'/'account.json')['complete'];R.mkdir();ctx=mp.get_context('spawn');start=time.monotonic();clock=None;ct=Counter();fin=Counter();b=0;ok=False;workers=[];ports=[]
    files=[E/'MODEL.md',E/'contract.json',E/'arena370.py',Path(__file__),ROOT/'src/rfl_longitudinal_feedback_v370/__init__.py',prev.E/'arena369.py',prior.P0/'report'/'learning_receipts.csv',prev.R/'report'/'factor.json',
         *[prev.LAST/f'{i}_0_weights.npz' for i in C['sources']],*[prior.P0/f'{i}_0_discover.npz' for i in C['sources']]]
    save(R/'start.json',dict(utc=B.old.m.utc(),pins=B.pin(files)))
    def collect(label):
        vv=[]
        for conn in ports:
            tag,d=conn.recv()
            if tag!=label:raise RuntimeError((tag,d))
            vv.append(d)
        return vv
    try:
        for i in C['sources']:
            parent,other=ctx.Pipe();pr=ctx.Process(target=child,args=(i,other));pr.start();other.close();ports.append(parent);workers.append(pr)
        assert collect('ready')==C['sources'];clock=time.monotonic();save(R/'training_start.json',dict(utc=B.old.m.utc(),seconds=C['seconds']))
        with (R/'completed_waves.jsonl').open('x',encoding='utf8',buffering=1) as stream:
            while b<C['max_waves']:
                for conn in ports:conn.send(('train',b))
                for d in collect('trained'):ct.update(d)
                b+=1;elapsed=time.monotonic()-clock;stream.write(json.dumps(dict(waves=b,seconds=elapsed,actual_cost=dict(ct)))+'\n');stream.flush()
                if elapsed>=C['seconds'] and b>=C['min_waves']:break
        trained=time.monotonic()-clock;save(R/'training_end.json',dict(utc=B.old.m.utc(),seconds=trained,waves=b,cost=ct,why='time_boundary' if trained>=C['seconds'] else 'wave_cap'))
        for conn in ports:conn.send(('blind',b))
        for d in collect('complete'):fin.update(d)
        for w in workers:w.join()
        ok=all(w.exitcode==0 for w in workers)
    finally:
        if not ok:
            for w in workers:
                if w.is_alive():w.terminate()
            for w in workers:w.join()
        for conn in ports:conn.close()
        save(R/'exit.json',dict(complete=ok,waves=b,training_cost=ct,final_cost=fin,seconds=time.monotonic()-start,utc=B.old.m.utc()))
    assert ok
if __name__=='__main__':main()
