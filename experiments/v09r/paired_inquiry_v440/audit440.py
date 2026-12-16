from field440 import *
from value440 import Pairs
from read439 import recover,ck_ticket
from readback437 import receipt,eq,next_tag
def audit(i):
 o=W/'field';f=o/f'run_{i}.jsonl.gz';meta=rd(o/f'exit_{i}.json');assert dig(f)==meta['sha'];lib=Library();head=Decisions();bank,kappa=frozen();rows=[];ex=Counter();nchecks=0
 with gzip.open(f,'rb') as stream:
  it=iter(map(json.loads,stream));tag=lambda name:next_tag(name,it)
  for s,buf in it:
   assert s=='panel';key,n=buf;ctx=[];rec=[]
   for rr in range(n):
    q,ties,v0=tag('case');assert [q['i'],q['k'],q['w']]==key and not q['original']['bit']&q['g']
    for tm,raw in enumerate(ties):
     assert raw['t']==tm and q['ties'][tm]==[raw['ctrl']['0']['bit'],raw['ctrl']['3']['bit'],raw['ref']['bit']] and U[receipt(raw,q['r'],q['g'])[1][3]]==0
    x=e.packx(q['original'],q['r'],q['g'],q['ties']);np.testing.assert_array_equal(x,q['x']);assert v0==bare(bank.scene(x,kappa));prep=lib.prep(x);rep=[];r1=[]
    for t in (10,16):
     assert tag('ordinary_issue')==[t,v0];raw,y0,p0=tag('ordinary_receipt');assert raw['t']==t and set(raw['ctrl'])=={'0',str(v0)};_,code,cost=receipt(raw,q['r'],q['g']);assert code[v0]==y0 and cost((0,v0))==p0
     vis=visible(q['r'],raw,v0,y0);post=Plan(lib.mixture(prep,vis),p0,v0,y0);P,sub,cv=head.read(shared(lib,prep,vis,p0),options(post));new=choice(P);old=post.best(range(NQ));extra=post.best(range(WHOLE,NQ));sq=choice(sub);cq=int(np.argmax(np.r_[0.,cv]));pred=tag('forecast')
     assert [pred[k] for k in ('iq','old','whole','sq','cq')]==[new,old,extra,sq,cq]
     for k,a in [('pred',P),('st',sub),('cv',cv),('prior_score',post.score)]:np.testing.assert_allclose(pred[k],a,rtol=1e-7,atol=1e-9)
     ck_ticket(pred['question'],post.ticket(new));rep.append((post,new,old,extra,sq,cq));r1.append(dict(y=y0,steps=p0,rhash=hashlib.sha256(vis.tobytes()).hexdigest(),pred=P.tolist(),st=sub.tolist(),cv=cv.tolist(),old=(post.score[1:]-post.score[0]).tolist()))
    rec.append(dict(root=q['root'],src=key+[q['h']],v0=v0,reps=r1));ctx.append((q,rep))
   perm=tag('exchange_locked');assert perm==permutation([q['root'] for q,_ in ctx]) and sorted(perm)==list(range(n))
   for ix,(q,rep) in enumerate(ctx):
    assert tag('run')==ix;oth=perm[ix];ex['cases']+=1;ex['self']+=int(oth==ix);ex['same_root']+=int(ctx[oth][0]['root']==q['root']);rec[ix]['paired_other_root']=ctx[oth][0]['root']
    for r,t in enumerate((10,16)):
     pp,new,old,whole,sq,cq=rep[r];r1=rec[ix]['reps'][r];expected=dict(paired=new,direct=0,v439=old,whole_again=whole,exchanged=ctx[oth][1][r][1],hidden=new,fixed=head.primary.fixed,trained=sq,calibrated=cq,cal_exchanged=ctx[oth][1][r][5]);assert tag('questions_locked')==expected;acts={}
     for nm in ARMS:
      qi=expected[nm];assert tag('issue')==[nm,qi];raw,ob,c=tag('optional');assert recover(q,raw,qi,t+1)==(ob,c);qv,ov=(0,0) if nm=='hidden' else (qi,ob);v=pp.nomination(qv,ov);no=v if pp.net[qv,ov,v-1].sum()>0 else 0;assert tag('nominate')==[v,no];raw,y,k=tag('confirmation');assert raw['t']==t+2 and set(raw['ctrl'])=={'0',str(v)};_,yc,pr=receipt(raw,q['r'],q['g']);assert y==yc[v] and k==pr((0,v));act=pp.act(qv,ov,v,y);C=r1['steps']+c+k;assert C<=B
      rr=tag('retain');assert rr==dict(q=qi,z=ob,v=v,u=y,a=act,noread=no,c0=r1['steps'],cq=c,cf=k,C=C);acts[nm]=rr;nchecks+=1
     r1['arms']=acts
    zz=[];cc=[];codes=[]
    for t in range(40,88):
     raw,ed,cy=tag('held');assert raw['t']==t and set(raw['ctrl'])=={'0','1','2','3'};ec,uc,_=receipt(raw,q['r'],q['g']);assert ed==[ec[k] for k in range(4)] and cy==[uc[k] for k in (1,2,3)];oo,price=panel(q,raw,cy);zz.append(oo);cc.append(price);codes.append(cy)
    assert tag('end')==q['root'];rec[ix]['held']=codes;pp=Pairs(zz,cc)
    for r in range(2):rec[ix]['reps'][r]['counterfactual_panel']=pp.labels(rep[r][0]).tolist()
    rows.append(rec[ix])
   assert tag('panel_end')==key
 assert len(rows)==meta['n'];f=o/f'read_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=2) as ff:ff.write(enc(rows))
 return dict(i=i,n=len(rows),checks=nchecks,exchange=ex,roots=sorted({r['root'] for r in rows}),sha=dig(f))
def main():
 o=W/'field';assert rd(o/'done.json')['cases']
 with ProcessPoolExecutor(8) as pool:s=list(pool.map(audit,range(8)))
 roots=set.union(*(set(v.pop('roots')) for v in s));studied=set(ar('id').tolist());hist=W/'history'
 for m in rd(hist/'done.json')['shards']:
  with np.load(hist/f"lastfield_{m['i']}.npz") as f:studied.update(f['id'].tolist())
 from data439 import S
 studied.update(np.load(S.parent/'fit'/'all_id.npy').tolist());assert not roots.intersection(studied)
 ans=dict(utc=time.time(),cases=sum(v['n'] for v in s),roots=len(roots),overlap=0,previous_root_union=len(studied),actual_final_decisions_checked=sum(v['checks'] for v in s),source=dig(Path(__file__)),shards=s);wr(o/'read.json',ans);print(enc({k:v for k,v in ans.items() if k!='shards'}),flush=True)
if __name__=='__main__':main()

