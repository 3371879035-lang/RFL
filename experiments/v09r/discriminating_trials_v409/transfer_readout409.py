"""Exploratory post-result decomposition, not a fitted gate or a fresh independent experiment."""
from rotation409 import *
def work(arg):
 out,i=arg;A=P/j(out/'start.json')['A'];banks={k:Bank.load(A/'models'/str(i)/(k+'.npz')) for k in 'UT'};cnt=defaultdict(Counter)
 for d in sorted((out/'capture'/str(i)).glob('*_blind')):
  traces={}
  with gzip.open(d/'native.jsonl.gz','rb') as f:
   for l in f:
    if b',"ordinary","episode",' in l:
     v=json.loads(l);traces[v[0],v[4]]=v[9]
  for k in 'UT':
   for r in j(d/(k+'_cases.json')):
    if 'opts' not in r:continue
    s=banks[k].from_public(traces[k,r['h']],r['g'],r['opts']);q=r['promise']['q']['learned'];t=np.array([[a['y'][str(j)] for j in range(6)] for a in r['future']],int);vv=payoff(t[:,:,1],t[:,:,2]);o=t[:,q,:];zz=np.array([symbol(x) for x in o]);a=s.cond[q,zz];m=np.repeat(s.prior[None,:],8,axis=0);m[:,q]=s.joint[q,zz,q]/s.marg[q,zz];b=m.argmax(1)
    for n,(c,u,g) in enumerate(o):
     key='not_executed' if c==0 else 'utility_changed' if u!=0 else 'goal_only' if g!=0 else 'executed_visible_only' if c==3 else 'executed_no_state_or_terminal_change'
     delta=float(vv[n,0,a[n]]-vv[n,0,b[n]]);cnt[key].update(first_draws=1,nom_diff=int(a[n]!=b[n]),win=int(delta>1e-12),loss=int(delta< -1e-12),tie=int(abs(delta)<=1e-12),delta=delta)
 return dict(i=i,groups=cnt)
def main():
 out=P/sys.argv[1];assert (out/'rotation.json').is_file();ids=j(out/'start.json')['sources']
 with ProcessPoolExecutor(min(5,len(ids))) as ex:R=list(ex.map(work,[(out,i) for i in ids]))
 c=defaultdict(Counter)
 for r in R:
  for k,v in r['groups'].items():c[k].update(v)
 old=j(out/'rotation.json')['sources'];n=sum(x['n'] for x in old);v=sum(x['pairs']['learned-self_only']['sum'] for x in old)
 assert sum(z['first_draws'] for z in c.values())==8*n and abs(sum(z['delta'] for z in c.values())/8-v)<1e-9
 write(P/'transfer_readout.json',dict(status='exploratory post-result decomposition; no fitted rule and no new simulator calls',root_count=n,new_simulations=0,groups=c,sources=R));print(c)
if __name__=='__main__':main()

