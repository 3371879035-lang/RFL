"""Check which side-to-side comparisons and third-action edges actually entered learning; no native redraw."""
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip
E=Path(__file__).resolve().parent;R=E/'bridge1'
def rd(p):return json.loads(p.read_bytes())
def gz(p):
 with gzip.open(p,'rt',encoding='utf-8') as f:return list(map(json.loads,f))
def packing(H):return [[*k,*v] for k,v in sorted(H.items())]
def u(b,z,g):return -1 if (b&~z) else int(bool((z&~b)&g))
def add(H,key,d):n,v=H.get(key,(0,0));H[key]=(n+1,v+d)
def main():
 assert rd(R/'exit.json')['complete'];events=Counter();prechoices=defaultdict(Counter);sums=defaultdict(Counter);switch=defaultdict(Counter);source_delta={};cross=defaultdict(Counter)
 for s in sorted(R.glob('[0-7]')):
  mem={k:{} for k in 'UT'};edges={k:{} for k in 'UT'};old=E/'intervene1'/s.name;loc={};project={};chosen=rd(s/'whole_choice_before_blind.json')
  for b in sorted(old.glob('*_practice')):
   Q=rd(b/'tests_and_ordinary_before_terminal.json')['questions'];Y=rd(b/'test_feedback.json')
   for z,y in zip(Q,Y):
    k=z['k'];assert z['root']==y['root'] and z['k']==y['k']
    for t,(a,b0) in enumerate(y['ends']):
     d=u(y['base'],a,z['g'])-u(y['base'],b0,z['g']);assert d==(1 if t==0 else -1)*y['d'][t];add(mem[k],(z['node'],t),d);events[k+'/from_cross']+=1
  assert {k:packing(v) for k,v in mem.items()}==rd(s/'actual_pair_memory.json')['memory']
  for ph,n in [('practice',2),('trial',1),('blind',2)]:
   for j in range(n):
    bb=s/f'{j:03}_{ph}';plan=rd(bb/'plans_before_terminals.json');out=rd(bb/'observed.json');nr={tuple(a):v for a,v,tr,rc in gz(bb/'terminal_routes.jsonl.gz')};assert {k:packing(v) for k,v in edges.items()}==rd(bb/'edge_memory_before.json');got=set();ys={k:Counter() for k in 'UT'}
    for k,rows in plan.items():
     for z,y in zip(rows,out[k],strict=True):
      assert z['root']==y['root'];orders={m:tuple(x) for m,x in z['orders'].items()};got.update(orders.values());bits={m:nr[key] for m,key in orders.items()};assert bits==y['bits'];b=bits['base'];vals={m:u(b,tz,z['g']) for m,tz in bits.items()};v=z['v'];ss=z['s'];inc=z['incoming']
      if ph=='practice':
       assert z['third'] and z['switches'] and len(z['switches'])==len(set(z['switches']))
       for rr in z['switches']:
        role='side' if rr==z['sub']['side'] else 'pool';dt=vals[role]-vals['raw'];assert dt==y['edge_delta'][str(rr)];add(edges[k],(v,ss,inc,rr),dt);events[k+'/third_edge_visits']+=1
      else:
       for m,r in vals.items():ys[k][m]+=r;sums[ph+'/'+k+'/'+m].update(n=1,safe=r>0,lost=r<0,net=r)
       if ph=='blind':
        assert orders['selected']==orders[loc[k]] and orders['project']==orders[project[k]]
        if orders['bridged']!=orders['raw']:
         label='third' if z['third'] else 'within';dx=vals['bridged']-vals['raw'];switch[k+'/'+label].update(n=1,better=dx>0,worse=dx<0,net=dx)
        dx=vals['bridged']-vals['raw'];source_delta.setdefault(k,Counter())[s.name]+=dx
        if z['third'] and orders['side']!=orders['raw']:cross[k].update(nominated=1,actually_kept=orders['bridged']==orders['side'],direct_better=vals['side']>vals['raw'],direct_worse=vals['side']<vals['raw'])
    assert got==nr.keys()
    if ph=='trial':
     for k in 'UT':
      m=ys[k];loc[k]='bridged' if m['bridged']>m['raw'] else 'raw';project[k]='bridged' if m['bridged']>max(m['main'],m['raw'],0) else 'main'
     assert chosen==dict(local=loc,project=project)
   if ph=='practice':assert {k:packing(v) for k,v in edges.items()}==rd(s/'tested_edges.json')
 exp=rd(R/'summary.json')
 for t,v in sums.items():
  for k,n in v.items():assert exp['scores'][t][k]==n
 with (R/'paired_readback.json').open('x',encoding='utf8') as f:json.dump(dict(evidence=events,switched=switch,third=cross,source_delta=source_delta,outcomes=sums),f,indent=2)
if __name__=='__main__':main()
