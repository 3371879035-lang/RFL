from fork_model396v2 import *
from concurrent.futures import ProcessPoolExecutor
import argparse
METHOD=('reset','column','project','replay')
FLAT=lambda:np.full((4,M),1/M)
def evidence(w,pp,a,fs):
 p1=pp[0,a,:,fs[0]];p2=pp[1,a,:,fs[1]];p1,p2=np.clip(p1,1e-20,1),np.clip(p2,1e-20,1)
 d=p1*p2;v=-np.log(max(1e-40,w[a]@d));w[a]=weights_after(w[a],d);return float(v)
def projection(q,val,init):
 def loss(a,w):
  now=np.einsum('hmf,m->hf',val[:,a],w);return -float(np.mean(np.sum(q[:,a]*np.log(np.maximum(1e-30,now)),axis=1)))
 ws=FLAT()
 for a in range(4):
  pp=val[:,a];v=q[:,a]
  def it(w):
   w=w.copy()
   for j in range(48):
    mix=np.einsum('hmf,m->hf',pp,w);tmp=w*np.einsum('hf,hmf->m',v/np.maximum(mix,1e-30),pp);w=tmp/tmp.sum()
   return w
  ws[a]=min((ws[a],init[a],it(ws[a]),it(init[a])),key=lambda t:loss(a,t))
 return ws
def get_rows(d,k,j):
 path=d/f'{j:03}_practice'
 f=path/'factual_answers.json'
 if not f.is_file():return []
 D=arr(path/(k+'_issued.npz'));ff=js(f)[k+'/condition'];rs={};ids={v for t in ff for w in t['paths'] for v in w[1:3]}
 with gzip.open(path/'acting.jsonl.gz','rt',encoding='utf8') as fh:
  for line in fh:
   if line.startswith('["finish",'):
    z=json.loads(line)
    if z[1] in ids:rs[z[1]]=z
 out=[]
 for t in ff:
  h=t['h'];a=t['a'];ex=[];rr=D['roots'][h];bt=int(hashcode(np.array([rr.min()]),396915)[0])%2==1
  for i,(_,b,alt,word) in zip(h,t['paths']):
   zb=rs[b];za=rs[alt];assert zb[2:5]==za[2:5]==[k,i,int(D['roots'][i])] and zb[5]==D['nom'][i] and za[5]==a and zb[7][:5]==za[7][:5] and zb[7][5][:2]==za[7][5][:2] and (word//4)%4==zb[6] and word%4==za[6]
   ex.append((D['x'][i],int(D['roots'][i]),int(D['u'][i]),int(D['g'][i]),D['o'][i],a,word,aux(za[7],zb[7])))
  q=packt(ex);q['p']=D['p0'][h,a];q['nu']=D['nu'][h,a];fs=DEL[q['T']].tolist();assert fs==t['observed'];X=tuple(D[n][h] for n in ['x','o','p0','nu','nom'])
  out.append((bt,X,q,a,fs))
 return out
def joinx(xx):return [np.concatenate(z) for z in zip(*xx)]
def fit_one(arg):
 i=arg;r=HERE/'run1';d=r/str(i);ct=js(HERE/'protocol.json');dest=HERE/'sleep1'/str(i);dest.mkdir();torch.set_num_threads(1);B.setup_cpu();res={};sav={}
 for k in K:
  D=arr(HERE/'background2'/(str(i)+k+'.npz'));prev=None;ws={u:FLAT() for u in METHOD};jury=[];recent=[];allroots=set();m=None;stats=Counter();log=[]
  for j in range(0,33,8):
   last=m;m=Condition(D,ct,ct['seed']+137*i+13*int(k=='T'),j);old=ws;ws={u:FLAT() for u in METHOD};chg={}
   if last is not None:
    # Old, publicly encountered activities only; no external answer enters the projection criterion.
    bridge=joinx(recent[-160:]);p0=last.parts(*bridge)['p'];p1=m.parts(*bridge)['p'];w=old['project'];target=np.einsum('namf,am->naf',p0,w)
    def kl(ws):return float(np.sum(target*(np.log(np.maximum(target,1e-30))-np.log(np.maximum(np.einsum('namf,am->naf',p1,ws),1e-30))),axis=-1).mean())
    ws['column']=old['column'].copy();ws['project']=projection(target,p1,w);chg={s:kl(ww) for s,ww in [('uniform',FLAT()),('old_columns',w),('project',ws['project'])]};assert chg['project']<=min(chg['uniform'],chg['old_columns'])+1e-8
    if jury:
     oldq=m.parts(*joinx([t[0] for t in jury]))['p'];wr0=ws['replay']
     for h,(xx,a,fs) in enumerate(jury):evidence(wr0,oldq[h*2:h*2+2],a,fs)
    stats.update(bridge_transitions=1,bridge_kl_uniform=chg['uniform'],bridge_kl_column=chg['old_columns'],bridge_kl_project=chg['project']);stats['replay_read_pairs']+=len(jury)
   if j==32:
    log.append(dict(begin=j,past_jury=len(jury),bridge=chg));break
   rows=sum((get_rows(d,k,h) for h in range(j,j+8)),[]);pp=m.parts(*joinx([x[1] for x in rows]))['p'];b0=len(jury)
   for h,(builder,xx,row,a,fs) in enumerate(rows):
    roots=set(map(int,row['root']));assert len(roots)==2 and not roots&allroots;allroots.update(roots);recent.append(xx);pf=pp[2*h:2*h+2]
    if builder:
     D=bagadd(D,row);stats['builder_pairs']+=1
    else:
     for u in METHOD:stats['prequential_pair_nll_'+u]+=evidence(ws[u],pf,a,fs)
     jury.append((xx,a,fs));stats['jury_pairs']+=1
   log.append(dict(begin=j,before_jury=b0,after_jury=len(jury),bridge=chg))
  assert len(allroots)==2*(stats['builder_pairs']+stats['jury_pairs'])
  res[k]=dict(count=dict(stats),log=log,unique_train_roots=len(allroots));sav[k]=dict(model=dumpmodel(m),weights=ws)
 torch.save(sav,dest/'condition.pt');put(dest/'fit.json',res);return i
def utilities(d,k):
 z=arr(d/(k+'_issued.npz'));rc=js(d/'ordinary.json')[k];real=js(d/'completed_programs.json')[k];Y=np.empty((len(real),4),int)
 for h,row in enumerate(real):
  n=z['nom'][h];assert int(z['roots'][h])==row['root'];B0=rc[h]['ref']['bit'];g=int(z['g'][h]);s=row['actual'];assert set(s)==(set(map(str,range(4))) if n>=0 else {'-3'})
  for a in range(4):Y[h,a]=uof(B0,s[str(a if n>=0 else -3)]['bit'],g)
 return z,Y
def scoreone(arg):
 i,ph=arg;out=HERE/'sleep1'/str(i);root=HERE/'run1'/str(i);sc=torch.load(out/'condition.pt',map_location='cpu',weights_only=False);rg=defaultdict(Counter);dec={}
 if ph=='blind':dec=js(out/'trial.json')['adopted']
 for k in K:
  m=restore_condition(sc[k]['model']);ws=sc[k]['weights']
  for j in range(3 if ph=='blind' else 1):
   z,y=utilities(root/f'{j:03}_{ph}',k);n=z['nom'];ii=np.arange(len(n));q=m.parts(*(z[t] for t in ['x','o','p0','nu','nom']));actions={nm:z[nm] for nm in ('natural','original','frozen')};actions.update({u:choice(np.einsum('nam,am->na',q['v'],ws[u]),n) for u in METHOD});actual={u:y[ii,np.maximum(0,a)] for u,a in actions.items()}
   if ph=='trial':
    dec[k]={u:max(['natural','original','frozen',u],key=lambda nm:int(actual[nm].sum())) for u in METHOD}
   if ph=='blind':
    for u in METHOD:actual[u+'/adopted']=actual[dec[k][u]];actions[u+'/adopted']=actions[dec[k][u]]
   for u,yy in actual.items():
    w=rg[k+'/'+u];w.update(n=len(n),relative_natural=int((yy-actual['natural']).sum()),relative_reset=int((yy-actual['reset']).sum()),relative_column=int((yy-actual['column']).sum()),relative_project=int((yy-actual['project']).sum()),relative_frozen=int((yy-actual['frozen']).sum()),different_reset=int((actions[u]!=actions['reset']).sum()),help_reset=int((yy>actual['reset']).sum()),harm_reset=int((yy<actual['reset']).sum()))
 put(out/(ph+'.json'),dict(metrics=rg,adopted=dec));return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['fit','trial','blind']);a=ap.parse_args();p=HERE/'sleep1'
 if a.stage=='fit':p.mkdir()
 if a.stage=='trial':assert (p/'fit_done.json').is_file()
 if a.stage=='blind':assert (p/'trial_done.json').is_file()
 with ProcessPoolExecutor(max_workers=4) as ex:
  for i in (ex.map(fit_one,range(8)) if a.stage=='fit' else ex.map(scoreone,[(i,a.stage) for i in range(8)])):print(a.stage,i,flush=True)
 out=defaultdict(Counter);ad=defaultdict(Counter)
 for i in range(8):
  d=js(p/str(i)/(a.stage+'.json'))
  if a.stage=='fit':
   for k0 in K:out[k0].update(d[k0]['count'])
  else:
   for k0,v in d['metrics'].items():out[k0].update(v)
   for k0,v in d['adopted'].items():
    for u,n in v.items():ad[k0+'/'+u][n]+=1
 put(p/(a.stage+'_done.json'),dict(metrics=out,adoptions=ad))
if __name__=='__main__':main()
