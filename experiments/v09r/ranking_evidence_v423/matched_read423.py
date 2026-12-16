from source423 import *
from report423 import allrows,gap
def prefix(fo,k):
 R={};sealed=None
 with gzip.open(fo/'chronology.jsonl.gz','rt',encoding='utf8') as src:
  for line in src:
   t=json.loads(line)
   if t[0]=='m' and t[1]=='predict423':sealed=t[2];break
   if t[0]=='n':
    wi,row=t[1:]
    if row[0]==k and row[2] in ('ref','episode','edit','whole'):R[wi,row[3]]=row
 assert sealed is not None
 # No verification/future observations or choices passed to card construction.
 d=read(fo/'records.json')['rows'];fields=('g','q','a','b','opts','base','f','one','two','three','first','side19','obs19','incident423','rt')
 return R,sealed,{u:{f:d[u][f] for f in fields} for u in sealed}
def worker(args):
 i,o,dest,ms=args;M=oldactor(False);C=learned(False);R=loader(False);W=weights421(False);B=Bank(P22/'bank'/'memory.npz');ow=fitted(False);ow['mine']=ms;out={}
 for w in range(32):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';rr,issued,cs=prefix(fo,k);keys=list(issued);z=[]
   if not keys:continue
   for u in keys:
    r=cs[u];tr=rr[int(u.split(':')[0]),r['first'][0]][9];ps=programs(r['opts']);cx,x=encode(tr,r['g'],r['opts'],ps);rt,px,st=pack(r,cx,x,ps);z.append((rt,px[:2],st,int(r['base']>=0),r['side19'],r['obs19']))
   pp=parents(M,C,R,W,B,*[np.array(b) for b in zip(*z)])
   for u,p in zip(keys,pp):
    r=cs[u];c=issued[u];ta=targets(r);g=ta[p['J']];t4=r['incident423'];t=token(t4,g);fc=issue(B,p,t,process(t4,g),ow,0);assert fc['mine']==c['oldrule'] and fc['base']==c['base'];q=fc['q'];nq=c['q'];incq=fc['j'];select=lambda a:fc['arms']['always_repeat' if a==incq else 'always_other'][:2];out[f'{w}/{k}/{u}']=[select(q),select(nq),r['rt']]
 f=dest/f'{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=2) as h:h.write(encode_json(out))
 return dict(i=i,n=len(out),sha=sha(f))
def assess(o,dest):
 rt=allrows(o);st=read(dest/'cards.json');cards={}
 for w in st['workers']:
  f=dest/f"{w['i']}.json.gz";assert sha(f)==w['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:cards[w['i']]=json.load(g)
 zs=[[],[]]
 for r in rt:
  c=r['card'];a,b,id=cards[r['i']][f"{r['w']}/{r['k']}/{r['u']}"];assert id==r['id'];U=np.r_[0,np.array(r['Yhalf']).sum(0)/32];val={};acts={}
  for n,(q,tab) in [('refreshed',a),('sameq_refreshed',b)]:
   acts[n]=np.array([tab[r['bits'][t][1][q]][r['obs'][t][q]] for t in range(4)]);val[n]=U[acts[n]+1]
  for name in ('new','old','sameq_mask','sameq_noreceipt','empirical'):acts[name]=np.array([a[name] for a in r['actions']]);val[name]=U[acts[name]+1]
  zs[c['inc']].append(dict(acts=acts,val=val,rare=max(c['hv'],c['lv'])<=.05,locked=c['oldlocks'][0]!=-9 and c['oldlocks'][0]==c['oldlocks'][1],q=a[0],newq=c['q'],oldq=c['oldq'],cost=r['cost'][0][a[0]],inc=c['inc']))
 out={}
 for g,rows in zip(('open','supported'),zs):
  d={};out[g]=d
  for key,grp in [('all',rows),('rare',[r for r in rows if r['rare']]),('old_locked',[r for r in rows if r['locked']]),('rare_old_locked',[r for r in rows if r['rare'] and r['locked']])]:
   if not grp:d[key]={'n':0};continue
   z={};d[key]=dict(n=len(grp),steps=sum(r['cost'] for r in grp),new_questions_different=sum(r['q']!=r['newq'] for r in grp),pairs=z)
   for x,y in [('new','refreshed'),('new','sameq_refreshed'),('refreshed','old'),('sameq_mask','sameq_refreshed'),('sameq_noreceipt','sameq_refreshed'),('refreshed','empirical')]:
    a=np.array([r['val'][x]-r['val'][y] for r in grp]);z[x+'--'+y]=dict(**gap(a[:,0]),different=sum(r['acts'][x][0]!=r['acts'][y][0] for r in grp),four=a.mean(0).tolist())
 dump(dest/'result.json',dict(complete=True,source=sha(o/'audit.json'),cards=sha(dest/'cards.json'),result=out));print(out['open']['all'])
if __name__=='__main__':
 o=P23/'exam1';dest=P23/'matched_replay';dest.mkdir();fit=P23/'matched_fit';rec=read(fit/'exit.json');me=rec['model']['best'];assert sha(fit/me['file'])==me['sha'];ms=dict(np.load(fit/me['file']));s=read(o/'audit.json');ids=[a['i'] for a in s['workers']]
 with ProcessPoolExecutor(len(ids)) as ex:ws=list(ex.map(worker,[(i,o,dest,ms) for i in ids]))
 dump(dest/'cards.json',dict(complete=True,workers=ws,fit=sha(fit/'exit.json'),protocol=sha(P23/'MATCHED_DATA.md'),script=sha(P23/'matched_read423.py')));assess(o,dest)
