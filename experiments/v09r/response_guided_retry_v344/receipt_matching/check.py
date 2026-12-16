from pathlib import Path
import sys
from collections import Counter,defaultdict
E=Path(__file__).resolve().parents[1];sys.path.insert(0,str(E))
from analysis344 import stream,save,rd,stats
def sequence(tr):return tuple(tuple(q[j] for j in (2,4,5,6,7)) for q in tr)
def run(i):
    mem=defaultdict(dict);S=defaultdict(Counter);cases={};outs={};active=None;ex={}
    def flush():
        if active not in ('practice','held') or not cases:return
        for r,now in cases.items():
            if not now:continue
            o=outs[r];a=o['B'];b=o['first'];s0=sequence(a['tr']);s1=sequence(b['tr']);z=a['z'];b1=b['rc']['b'];y=b['z'];literal=(now['b'],now['g'])
            root_key=(tuple(a['rc']['x']),a['rc']['k'],b1,z,y)
            for arm,k in [('same_opening_and_terminals',root_key),('also_same_two_first_responses',(*root_key,s0[0],s1[0]))]:
                if active=='practice':
                    mem[arm][k]=(r,literal,s0,s1);continue
                c=S[arm];c['eligible']+=1
                if k not in mem[arm]:continue
                prev,old,v0,v1=mem[arm][k];c['matched']+=1;different=s0!=v0 or s1!=v1
                if not different:assert literal==old
                cur=stats(z,o[str(literal[0])]['z'],literal[1]);was=stats(z,o[str(old[0])]['z'],old[1]);c.update(different_receipts=different,changed_pair=literal!=old,changed_b=literal[0]!=old[0],own_rescue=cur['rescue'],borrowed_rescue=was['rescue'],own_harm=cur['harm'],borrowed_harm=was['harm'],own_only=bool(cur['rescue'] and not was['rescue']),borrowed_only=bool(was['rescue'] and not cur['rescue']))
                if cur['rescue']!=was['rescue']:
                    cat=arm+('/own_only' if cur['rescue'] else '/borrowed_only')
                    if cat not in ex:ex[cat]=dict(i=i,root=r,previous=prev,opening=k[:5],current=literal,previous_nomination=old,Z=z,Y1=y,own_result=o[str(literal[0])]['z'],borrowed_result=o[str(old[0])]['z'])
    for x in stream(E/'run1'/f'{i}.jsonl.gz'):
        ev=x['ev'];ph=x.get('ph');r=x.get('r')
        if ev=='initial_questions':
            flush();cases={};outs={};active=ph
        elif ev=='next_questions' and active in ('practice','held'):
            cases={x['rr'][j]:q['F'] for j,q in zip(x['eligible'],x['q'])}
        elif ev=='path' and active in ('practice','held') and x['phase']==active:
            outs.setdefault(r,{})[x['tok']]=x
        elif ev in ('verify_ask','end') and active in ('practice','held'):
            flush();cases={};outs={};active=None
    return dict(i=i,stats=S,examples=ex)
def main():
    assert rd(E/'run1/exit.json')['complete'];ss=[run(i) for i in range(8)];total=defaultdict(Counter)
    for s in ss:
        for k,c in s['stats'].items():total[k].update(c)
    save(Path(__file__).parent/'results.json',dict(pooled=total,sources=ss,extra_episodes=0));print('matched actual earlier practice receipts',dict(total))
if __name__=='__main__':main()

