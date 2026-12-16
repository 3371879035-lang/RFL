"""Extract practice-only, public predictions paired with subsequently purchased results. No blind data, future rollouts or fitting."""
from native445b import *
def one(i):
 inp=W/'practice_b'/f'raw_{i}.jsonl.gz';o=W/'forecast_feedback';ticket=o/f'practice_{i}.jsonl.gz';sig=rd(W/'practice_b'/f'exit_{i}.json');assert dig(inp)==sig['raw'];lib=Library();atlas=BothAtlas(lib);cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');ct=Counter();idx=-1
 with gzip.open(inp,'rb') as fp,gzip.open(ticket,'xt',encoding='utf8',compresslevel=1) as out:
  for line in fp:
   if line.startswith(b'["future"'):continue
   typ,v=json.loads(line)
   if typ=='case':
    src=v;idx+=1;at,cc,ids=atlas.lookup(np.asarray(src['x']));ah=Expert(at,cfg['k']);mm=ah;old=Expert(lib.task(src['x']),cfg['k']);n=0
   elif typ=='source':
    t,q,z,c,p=v;v0=single(old).nominate(0,0,False) if n==6 else None;assert q==(SOURCE[n] if n<6 else fullq(0,v0));old=old.updated(q,z);mm=mm.updated(q,z);n+=1
   elif typ=='carry':
    I=v[0];assert I==(v0 if single(old).gain(0,v0)>0 else 0);base=mode(mm,ah,cfg['rho'],'active')
   elif typ=='branch':branch=v;first=None;closed=False
   elif typ=='trial' and v[0]==12 and v[1]==COMMON:
    _,_,z,cp,_=v;h=base.read(COMMON,z);c=Composer(h,I,cp,cc)
   elif typ=='first_signed':
    cert=v;q=c.foreign(cert['q']);signed=Signed(c,q,atlas,ids);tab=signed.table(2,.5);assert np.allclose(signed.jh,cert['joint']) and np.array_equal(tab['v'],cert['vt'][2:])
   elif typ=='nominate' and v[0]=='old_first':
    nm,t,inc,nom,pre,extra,lev,sz=v;assert not closed and inc==I
    if lev==0:ct['no_special_question']+=1;continue
    assert lev==2;cell=2*sz[0]+sz[1];assert tab['v'][cell]==nom and tab['pre'][cell]==pre;pr=np.asarray(tab['p_confirmation'][cell]);keep=tab['keep'][cell];effectgrid=sg(I,nom)*VAL;pe=[float(pr[effectgrid==y].sum()) for y in (-2,-1,0,1,2)];ee=float(pr@effectgrid);pk=float(pr@keep);assert abs(sum(pe)-1)<1e-9
    first=dict(join=[i,idx,branch],context=dict(inc=I,question=q.code(),antagonists=c.ab,hypothesis_process_forecasts=signed.jh,actual_process=sz,nominee=nom,pre_trial_action=pre),before_whole=dict(predicted_p_delta_minus2_to_2=pe,predicted_delta=ee,predicted_p_keep=pk))
   elif typ=='keep' and v[0]=='old_first':
    _,z,cost,action=v;closed=True
    if first is None:continue
    observed=float(effectgrid[z]);ret=int(action[0]==nom);assert ret==bool(keep[z]);initial=int(pre==nom);ct[('initially_favor_' if initial else 'initially_oppose_')+('retain' if ret else 'veto')]+=1;ct['records']+=1
    first['after_whole']=dict(public_code=z,observed_delta=observed,retained=ret,delta_error=observed-ee,keep_error=ret-pk,probability_given_to_observed_delta=pe[int(observed)+2],trial_steps=cost,paid_steps=action[1])
    out.write(enc(first)+'\n')
 meta=dict(shard=i,source=sig['raw'],wrote=dig(ticket),counts=ct);return meta
def main():
 o=W/'forecast_feedback';o.mkdir();wr(o/'start.json',dict(source=dig(Path(__file__)),practice=dig(W/'practice_b'/'done.json'),scope='practice only, after field, no outcomes or fits in blind; full-report distribution reconstructed from signed inputs rather than claimed logged verbatim'))
 with ProcessPoolExecutor(8) as pp:ss=list(pp.map(one,range(8)))
 ct=sum((Counter(r['counts']) for r in ss),Counter());wr(o/'summary.json',dict(counts=ct,shards=ss,utc=time.time()));print(enc(ct))
if __name__=='__main__':main()

