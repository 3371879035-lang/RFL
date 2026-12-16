from arena449 import *
def collect(i):
    ph='discovery';o=ROOT/ph;ct=Counter();rows=[];stuff=old.tools447()
    with gzip.open(o/('raw_%d.jsonl.gz'%i),'xt',encoding='utf8',compresslevel=1) as out:
        def note(k,v):out.write(enc([k,v])+'\n')
        for s,boards in cases(i,ph,o,ct):
            note('case449',s);pairs,common=old.inherited(s,boards,stuff,note,ct)
            for b,(j,lan) in enumerate(pairs):
                v=lan[1];note('admit449',[b,w.admission(v),common])
                if not v['g']:continue
                g=Plant(j,s,v['F']);F=g.F;valid=np.flatnonzero(g.legal);X=v['X'];A=feat(g.rules,F,g.old,g.legal,g.g);p=[];ys=[];cs=[];app=[];ct['eligible']+=1
                for t in [*range(100,108),*range(200,216)]:
                    ref,rr=g.trial(t,valid);note('panel449',[b,t,compact_receipt(ref,rr)]);d=np.zeros(16,'i1');c=np.zeros(16,'i2')
                    for a0 in valid:
                        a=int(a0);d[a]=dy(ref,rr,g.g,F,a);c[a]=price(ref,rr,F,a)
                    bill=ref['steps']+sum(len(u['sub']) for u in rr.values());ct['acquisition_steps' if t<200 else 'future_steps']+=bill;ct['native_program_applications']+=len(rr)
                    if t<200:
                        z=np.zeros((16,39),'i2')
                        for a0 in valid:z[a0]=process(rr[F],rr[a0],g.rules)
                        p.append(z);ys.append(d);cs.append(c)
                    else:app.append(d)
                rows.append(dict(rt=s['root'],b=b,k=s['k'],X=X,A=A,valid=g.legal,legacy=g.old,F=F,Y=app,Z=p,D=ys,C=cs))
            note('end449',s['root'])
    return shard(o,i,rows,ct)
if __name__=='__main__':
    p='discovery';begin(p,['PROTOCOL.md','arena449.py','collect449.py'])
    with ProcessPoolExecutor(8) as ex:rs=list(ex.map(collect,range(8)))
    done(p,rs)
