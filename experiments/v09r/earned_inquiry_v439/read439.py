from field439 import *
from readback437 import check_path,eq,receipt,next_tag
import hashlib
def ck_ticket(got,want):
 assert set(got)==set(want) and got['would_nominate']==want['would_nominate']
 for key in want:
  if key!='would_nominate':eq(got[key],want[key])
def recover(q,rc,ix,t):
 if ix==0:assert rc=={'kind':'none'};return 0,0
 if ix>=WHOLE:
  raw=rc['raw'];v=ix-WHOLE+1;assert rc['kind']=='whole' and raw['t']==t and set(raw['ctrl'])=={'0',str(v)};_,cs,p=receipt(raw,q['r'],q['g']);return cs[v],p((0,v))
 assert rc['kind']=='local' and rc['t']==t;d=(ix-1)//3;lag=LAG[(ix-1)%3];assert rc['d']==d and rc['lag']==lag;t0,fr,to=q['r'][d//2];tt=t0+lag;l,h=rc['l'],rc['h'];a,b=ED[d];lo,n=check_path(l,tt,a,q['r']);hi,m=check_path(h,tt,b,q['r'])
 assert l['sub'][:t0]==h['sub'][:t0] and l['did'][:t0]==h['did'][:t0] and all(hi[j]==v for j,v in lo.items() if j<=t0)
 code=birth(l['sub'][t0] if n>t0 else None,fr,l['did'][t0] if n>t0 else None,h['did'][t0] if m>t0 else None,lo.get(tt),hi.get(tt))
 return code,n+m
def worker(i):
 o=H/'field';p=o/f'run_{i}.jsonl.gz';assert dig(p)==rd(o/f'exit_{i}.json')['sha'];lib=Library();bank,k=frozen();rows=[]
 with gzip.open(p,'rb') as fp:
  iterator=iter(map(json.loads,fp));tag=lambda v:next_tag(v,iterator)
  for name,payload in iterator:
   assert name=='case';q,ties,v0=payload;assert not q['original']['bit']&q['g']
   for tm,raw in enumerate(ties):
    assert raw['t']==tm and q['ties'][tm]==[raw['ctrl']['0']['bit'],raw['ctrl']['3']['bit'],raw['ref']['bit']] and U[receipt(raw,q['r'],q['g'])[1][3]]==0
   x=e.packx(q['original'],q['r'],q['g'],q['ties']);np.testing.assert_array_equal(q['x'],x);s=bank.scene(x,k);assert v0==bare(s);prep=lib.prep(x);pm=lib.mixture(prep,None);reps=[]
   for t in (10,16):
    assert tag('common_issued')==[t,v0];raw,y0,p0=tag('common_receipt');assert raw['t']==t and set(raw['ctrl'])=={'0',str(v0)};_,cy,pr=receipt(raw,q['r'],q['g']);assert (y0,p0)==(cy[v0],pr((0,v0)))
    terminal_sig=[raw['ref']['bit'],raw['ref']['steps'],raw['ctrl']['0']['bit'],len(raw['ctrl']['0']['sub']),raw['ctrl'][str(v0)]['bit'],len(raw['ctrl'][str(v0)]['sub'])]
    vis=visible(q['r'],raw,v0,y0);pre=Plan(pm,p0,v0,None);post=Plan(lib.mixture(prep,vis),p0,v0,y0);wh=issues(post,pre);obs=tag('issues');eq(obs['q'],wh);eq(obs['scores'],post.score);eq(obs['masked_scores'],pre.score);ck_ticket(obs['pre_ticket'],pre.ticket(wh['pre_receipt']))
    for j in set(wh.values()):
     ck_ticket(obs['tickets'][str(j)],post.ticket(j))
    st,ns=s.update(s.prior,s.nn,v0,y0);oldnom=s.nominate(st,ns)[0];res={}
    for nm in NAMES:
     ix=wh[nm];assert tag('buy')==[nm,ix];rc,o0,pe=tag('observation');assert recover(q,rc,ix,t+1)==(o0,pe)
     jj,oo=(0,0) if nm=='extra_hidden' else (ix,o0);v,fo=tag('nominate');assert v==(oldnom if nm=='old_ordinary' else post.nomination(jj,oo));eq(fo,(s.forecast(st,ns)@EYE) if nm=='old_ordinary' else post.post_fore(jj,oo))
     raw,y,pc=tag('confirm');assert raw['t']==t+2 and set(raw['ctrl'])=={'0',str(v)};_,cy,pr=receipt(raw,q['r'],q['g']);assert (y,pc)==(cy[v],pr((0,v)))
     if nm=='old_ordinary':w,n=s.update(st,ns,v,y);act=s.leave(w,n,v)
     else:act=post.act(jj,oo,v,y)
     a=tag('keep');eq(a,dict(name=nm,iq=ix,o=o0,nom=v,act=act,y=y,common=p0,extra=pe,confirm=pc,total=p0+pe+pc));assert a['total']<=128;a['p']=fo
     prior_net=float(s.forecast(st,ns)[v-1]@U) if nm=='old_ordinary' else float(post.net[jj,oo,v-1].sum());a['if_final_read_hidden']=v if prior_net>0 else 0;res[nm]=a
    iq=wh['adaptive'];tick=post.ticket(iq);focus=tick['focus']-1;possible=np.array(tick['possible']);fns=np.array([(-1 if v is None else v) for v in tick['would_nominate']]);cond=np.array(tick['if_effect']);act_obs=res['adaptive']['o'];prior=np.asarray(tick['before']);prH=np.array(res['adaptive']['p'])[focus]
    reps.append(dict(y=y0,cost=p0,terminal_sig=terminal_sig,rhash=hashlib.sha256(vis.tobytes()).hexdigest(),focus=focus+1,before=prior.tolist(),after=prH.tolist(),if_effect=cond[:,act_obs].tolist(),obs_p=float(possible[act_obs]),alt_nom_prob=float(possible[fns!=res['direct']['nom']].sum()),forecast_tv=float(abs(cond[2]-cond[0]).sum()/2),argmax_diff=bool(cond[2].argmax()!=cond[0].argmax()),pred_adv=float(post.score[iq]-post.score[0]),arms=res))
   yy=[]
   for t in range(40,88):
    raw,es,cs=tag('held');assert raw['t']==t and set(raw['ctrl'])=={'0','1','2','3'};ed,cy,_=receipt(raw,q['r'],q['g']);assert es==[ed[a] for a in range(4)] and cs==[cy[a] for a in (1,2,3)];yy.append(cs)
   assert tag('end')==q['root'];rows.append(dict(root=q['root'],src=[i,q['k'],q['w'],q['h']],v0=v0,reps=reps,held=yy))
 assert len(rows)==rd(o/f'exit_{i}.json')['n'];dst=o/f'rows_{i}.json.gz'
 with gzip.open(dst,'xt',encoding='utf8',compresslevel=2) as ff:ff.write(enc(rows))
 return dict(i=i,n=len(rows),roots=list(set(z['root'] for z in rows)),sha=dig(dst))
if __name__=='__main__':
 o=H/'field';assert rd(o/'done.json')['workers']
 with ProcessPoolExecutor(8) as pp:res=list(pp.map(worker,range(8)))
 test=set.union(*(set(z.pop('roots')) for z in res));hist=set(int(v) for v in ar('id'));inner=set(np.load(S.parent/'fit'/'all_id.npy').tolist());assert not test.intersection(hist|inner)
 rr=dict(cases=sum(v['n'] for v in res),roots=len(test),overlap=0,history_roots=len(hist),shards=res,code=dig(Path(__file__)),utc=time.time());wr(o/'read.json',rr);print(rr['cases'],rr['roots'],flush=True)

