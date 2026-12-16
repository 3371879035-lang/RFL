from arena369 import *
def rowkey(k,m):return k+'/'+m
class Study(Arena):
    def practice(self,b,P,H,receipts):
        n=C['n'];a=P['assign'];f=P['features'];z=P['orig'];st={};books={k:ballot(P,self.i,b,k) for k in K};cache={};fits={};sizes={}
        for k in K:
            for met in METHOD:
                key=k,met;st[key]=dict(L=np.zeros(len(nn.family)),wrongL=np.zeros(len(nn.family)),js=[],u=[],wt=[],cost=0,snap={},n640=0)
                s=st[key];s['snap']['step640']=nn.online(s['L'],self.mem[key])
        for t in range(n):
            shown={};wants={}
            for (k,met),s in st.items():
                key=k,met;groups,coins,wrong=books[k];ids=groups[t];e=P['experts'][k];w=nn.online(s['L'],self.mem[key]);pred,g=nn.forecast(a[ids],e[ids],w)
                q=nn.qdist(met,g,e[ids]);ix=nn.lottery(q,float(coins[t]));j=int(ids[ix]);wants[key]=(j,int(wrong[j]),float(q[ix]),len(ids))
                shown[rowkey(k,met)]=dict(j=j,root=P['roots'][j],wr=int(wrong[j]),q=float(q[ix]),size=len(ids),experts=e[j].tolist(),belief=g[ix].tolist(),
                    pred=pred[ix].tolist(),ig=float(nn.info(g[ix:ix+1],e[j:j+1])[0]),coin=float(coins[t]))
            log(self.f,'predict',bout=b,t=t,shown=shown)
            fresh=sorted({v[0] for v in wants.values()}-cache.keys())
            for j in fresh:cache[j]=self.paired('ask',P,j)
            after={}
            for (k,met),(j,wrong,q,size) in wants.items():
                key=k,met;s=st[key];u,n0,n1,z0,z1=cache[j];y=1+(1-2*int(z[j]))*u;logp=np.log(P['experts'][k][j,:,y])
                s['L']+=logp[a[j]];s['wrongL']+=logp[a[wrong]];s['js'].append(j);s['u'].append(u);s['wt'].append(1/(q*size));s['cost']+=n0+n1-1
                live=nn.online(s['L'],self.mem[key])
                if t+1 in (12,24,48):s['snap']['post'+str(t+1)]=live
                if s['cost']<=C['step_cut']:s['snap']['step640']=live;s['n640']=t+1
                after[rowkey(k,met)]=dict(j=j,y=y,u=u,z0=z0,z1=z1,plus=n0+n1-1,cost=s['cost'])
            log(self.f,'received',bout=b,t=t,fresh=fresh,after=after)
        sealed={};dump={}
        for (k,met),s in st.items():
            key=k,met;v=s['snap'];e=P['experts'][k];_,v['cold48'],v['flat48'],new=nn.infer(s['L'],self.mem[key])
            v['wrong48'],_,_,wn=nn.infer(s['wrongL'],self.wmem[key])
            js=np.array(s['js']);us=np.array(s['u']);wt=np.array(s['wt']);jj=js[24:];last=receipts[k]
            pred=nn.forecast(a[jj],e[jj],v['post24'])[0]
            v['residual48'],rz=nn.residual(f[jj],pred,z[jj],us[24:],wt[24:],C['ridge'])
            def cat(old,new):return np.concatenate([old,new],axis=0)
            wi=H[k][0];v['refit48'],_,dz=layer.learn(cat(last['h'],P['h'][js]),cat(last['l'],P['l'][js]),wi,cat(last['orig'],z[js]),cat(last['goal'],P['goal'][js]),cat(last['u'],us),cat(last['w'],wt),H['center'],H['radius'],'context36',C['ridge'])
            assert len(set(js))==48 and not np.intersect1d(last['roots'],np.asarray(P['roots'])[js]).size
            for typ,value in v.items():dump[k+'_'+met+'_'+typ]=value
            for nm,mm in [('start',self.mem[key]),('end',new),('wrongstart',self.wmem[key]),('wrongend',wn)]:
                dump[k+'_'+met+'_'+nm]=np.r_[mm[0],mm[1]]
            kmet=rowkey(k,met);sealed[kmet]=dict(n=48,n640=s['n640'],cost=s['cost'],shared_odds_before=self.mem[key][1],shared_odds_after=new[1],residual=rz,refit=dz)
            self.mem[key]=new;self.wmem[key]=wn;fits[key]=v
        np.savez_compressed(R/f'{self.i}_{b}_states.npz',**dump)
        log(self.f,'freeze',bout=b,summary=sealed);return fits,len(cache)
    def run(self):
        self.mem={(k,m):nn.fresh() for k in K for m in METHOD};self.wmem={key:nn.fresh() for key in self.mem};ab=0;asked=0
        for b in C['bouts']:
            H=rd(LAST/f'{self.i}_{b}_weights.npz');th,receipts=original(self.i,b)
            D=self.materials('ask',b,H,th);fits,unique=self.practice(b,D,H,receipts);ab+=len(D['ids'])-unique;asked+=unique;self.free(D);del D
            kept=None;portfolio=None
            for ph in ('trial','blind'):
                P=self.materials(ph,b,H,th);M={};files={}
                for k in K:files[k],M[k]=policies(P,H,k,fits)
                np.savez_compressed(R/f'{self.i}_{b}_{ph}_pred.npz',**files)
                log(self.f,'seal',ph=ph,bout=b,kept=kept,portfolio=portfolio)
                pa,u,ex=self.measure(ph,dict(P,M=M));ab+=ex;sc=prior.old.score(M,pa,u)
                if ph=='trial':
                    kept={k:[int(v>0) for v in ss] for k,ss in sc.items()};portfolio={}
                    for k in K:
                        portfolio[k]={}
                        for met in METHOD:
                            pool=[0,*[LABEL.index(met+'/'+n) for n in ('post48','residual48','refit48')]]
                            portfolio[k][met]=int(max(pool,key=lambda j:sc[k][j]))
                log(self.f,'finished',ph=ph,bout=b,scores=sc,kept=kept,portfolio=portfolio);self.free(P)
        cc=dict(self.cost,prefix_only_steps=ab,physical_steps=self.cost['steps']+ab,unique_inquiry_pairs=asked);log(self.f,'end',cost=cc);return cc
def work(i):
    try:
        B.setup_cpu()
        with gzip.open(R/f'{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:cc=Study(i,f).run()
        save(R/f'{i}.json',cc);print('source',i,cc,flush=True)
    except Exception:
        (R/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    R.mkdir();assert read(LAST/'exit.json')['complete'] and read(LAST/'report'/'report.json')['complete']
    start=time.monotonic();ok=False
    pin=[E/'MODEL.md',E/'contract.json',E/'arena369.py',Path(__file__),ROOT/'src/rfl_prequential_scope_v369/__init__.py',PRE/'run368.py',ROOT/'src/rfl_conditional_scope_v368/__init__.py',ROOT/'src/rfl_contestable_incumbent_v367/__init__.py',prior.P0/'report'/'learning_receipts.csv',LAST/'freeze.json',
         *(LAST/f'{i}_{b}_weights.npz' for i in C['sources'] for b in C['bouts']),*(prior.P0/f'{i}_{b}_discover.npz' for i in C['sources'] for b in C['bouts'])]
    save(R/'start.json',dict(pins=B.pin(pin),utc=B.old.m.utc()))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as ex:list(ex.map(work,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (R/f'{i}.json').exists()];cc=Counter()
        for i in done:cc.update(read(R/f'{i}.json'))
        ok=ok and len(done)==len(C['sources']) and cc['episodes']<=C['max_episodes'] and cc['physical_steps']<=C['max_steps']
        save(R/'exit.json',dict(complete=ok,done=done,cost=cc,seconds=time.monotonic()-start,utc=B.old.m.utc()))
    assert ok
if __name__=='__main__':main()
