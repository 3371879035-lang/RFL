from pathlib import Path
D=Path(__file__).resolve().parent
def edit(f,a,b):
 p=D/(f+'471.py');s=p.read_text(encoding='utf-8');assert a in s,a;p.write_text(s.replace(a,b),encoding='utf-8')
edit('world','def routes(v):',"""def hazards(z):
 if not z:return []
 s=z.get('spatial',[])
 if s:
  end=tuple(s[-1][2:4]);safe=next((tuple(row[:2]) for row in reversed(s) if row[6]),end)
  return list(dict.fromkeys([end,safe]))
 return list(dict.fromkeys([tuple(z['end'])] if 'end' in z else []))
def regions(v,ans):
 sources=hazards(v)+hazards(ans[1] if ans else None)
 return [(*xy,k) for xy in dict.fromkeys(sources) for k in (22,23,24,25,26,27)]
def routes(v):""")
edit('loop',"return {k:v[k] for k in ('y','n','ev','when','sites')}","return dict(end=v['path'][-1],**{k:v[k] for k in ('y','n','ev','when','sites')})")
edit('loop',"for rt in routes(v)","for rt in (routes(v)+regions(v,None))")
edit('loop',"for a in routes(v)","for a in (routes(v)+regions(v,ans))")
edit('loop',"if held[1]>=0 else None","if held[1]>=0 and st['v']['sites'] else None")
edit('brain'," candidates=[s for s", """ if q[3]>=16:
  hs=hazards(v)
  return (q[0],*hs[0],q[3]) if hs else (q[0],*EMPTY)
 candidates=[s for s""")
edit('brain',"early=1/(1+np.exp(-o[:,9].clip(-20,20)));chance=early*np.max(ch,axis=1)","chance=ch.sum(axis=1)")
edit('fit',"qs=[(p[0],*a) for a in routes(v)]","""# All region sources; paired current exits sampled uniformly across different forks.
 ev=routes(v);g.shuffle(ev)
 qs=[(p[0],*a) for a in ev[:6]+regions(dict(v,end=v['path'][-1]),ans)]
 v['end']=v['path'][-1]""")
edit('fit',"q>=d or q[1:3]!=d[1:3]","q>=d")
edit('fit',"conditional=y[:,6:8]/torch.clamp(y[:,9:10],min=1/3)","conditional=y[:,6:8]")
edit('fit',"*y[:,9:10]).mean()",").mean()")
edit('fit',"1.8*o[:,9].sigmoid()*o[:,6:8].sigmoid().sum(1)","2.8*o[:,6:8].sigmoid().sum(1)")
edit('spatial'," k=q[3]%8;possible=",""" if q[3]>=16:
  radius=(12,23,34)[(q[3]-16)%3];ds=np.max(np.abs(raw[:,:2]-center),axis=1)
  admiss=np.flatnonzero((raw[:,5]>0)&(ds<=radius))
  start=int(admiss[0]) if len(admiss) else -1
  out.extend([1.,radius/34,float((q[3]-16)%2),float(start>=0),(start+1)/256,(ds<=radius).mean(),ds.min()/64,ds.mean()/64,ds[-1]/64,z['n']/256,near.mean(),raw[:,6].mean()])
  v=np.array(out,'f');assert len(v)==SIZE;cache[key]=v;return v
 k=q[3]%8;possible=""")

