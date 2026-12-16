from shared415 import *
def check(out):
 groups={'all':Counter(),'both_original':Counter(),'own_original':Counter()};sources=[];example={}
 for src in sorted((out/'capture').iterdir()):
  if not src.is_dir():continue
  counts=Counter()
  for dp in sorted(src.glob('*_blind')):
   for k in 'UT':
    for r in read(dp/(k+'_cases.json')):
     if 'q' not in r:continue
     f=r['F']['long'];a=f['a'];b0=f['pre'];b1=f['other'];q=r['q'];uq=r['first_test']['y'][str(q)][1];ua=r['second']['y'][str(a)][1];uu=dict(r['third']['y'])
     if r['observer']:uu.update(r['observer']['y'])
     k0=samekeep(q,uq,a,ua,b0,uu[str(b0)][1]);k1=samekeep(q,uq,a,ua,b1,uu[str(b1)][1]);V=np.array([[z['y'][str(j)][1] for j in (b0,b1)] for z in r['held']]);h0,h1=V[:4].mean(0),V[4:].mean(0);avg=(h0+h1)/2
     strict=(h0>0)&(h1>0);harm=(h0<0)&(h1<0);dd=h0[1]-h0[0];ee=h1[1]-h1[0];picked=int(h0.argmax()) if max(h0)>0 else -1;future=h1[picked] if picked>=0 else 0.;own=int(r['B']['read']==b1)
     row=dict(n=1,pre_good=bool(strict[0]),pre_harm=bool(harm[0]),rival_good=bool(strict[1]),rival_harm=bool(harm[1]),any_good=bool(strict.any()),any_harm=bool(harm.any()),stable_branch_gap=bool(dd*ee>0),blind_keep_gain=float(avg[own]),blind_keep_good=bool(avg[own]>0),blind_keep_harm=bool(avg[own]<0),first_half_chooses=picked>=0,second_half_gain=float(future),second_half_good=bool(future>0),second_half_harm=bool(future<0),second_half_tie=bool(picked>=0 and future==0))
     groups['all'].update(row)
     if r['lock']['read']==-1:groups['own_original'].update(row)
     if k0==k1==-1:
      groups['both_original'].update(row);counts.update(row)
      typ='help_left' if strict[own] else 'harm_avoided' if harm[own] else None
      if typ and typ not in example:example[typ]=dict(root=r['rt'],track=k,source=src.name,ff=f['a'],pre=b0,rival=b1,paid_A=r['second']['y'][str(a)],paid_selected_B=uu[str(r['B']['read'])],first4=h0.tolist(),last4=h1.tolist())
  sources.append({'i':src.name,'both_original':counts})
 return groups,sources,example
if __name__=='__main__':
 out=ROOT/sys.argv[1];raw=read(out/'audit.json');assert raw['complete'];g,s,ex=check(out);assert g['both_original']['n']==raw['families']['long']['same_original']
 dump(out/'retention.json',dict(plan=sha(ROOT/'RETENTION_QUESTION.md'),source=sha(ROOT/'retention415.py'),groups=g,by_source=s,examples=ex));print(g['both_original'])

