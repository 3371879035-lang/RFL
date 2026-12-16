"""Decompose the three actually accepted witnesses. Stored predictions, no refit/repick/evaluation call."""
from results427 import P,read,write
import gzip,json
import numpy as np
if __name__=='__main__':
 out=[]
 for f in sorted((P/'blind1').glob('verified_*.json.gz')):
  for r in json.loads(gzip.open(f,'rt',encoding='utf8').read()):
   if r['stratum']!=1 or not r['tie'] or r['decision']['bridge']['winner'] is None:continue
   a=r['decision'];z=a['receipt'];s=z//16;bb=z%16//4;e=z%4;c=r['prospect'];fct=a['bridge'];w=fct['winner'];pk=np.array(c['prior_K']);L=np.array(c['witness_by_K']).reshape(3,5,4,4)
   def cond(x):v=pk*x;return v/v.sum()
   def lr(x,y):return float(np.log(x[w]/x[1-w])-np.log(y[w]/y[1-w]))
   ps=cond(L[:,s].sum((1,2)));pb=cond(L[:,s,bb].sum(1));pf=cond(L[:,s,bb,e]);assert np.allclose(pf,fct['after_facts']) and np.allclose(ps,fct['after_score']);d1=lr(pb,ps);d2=lr(pf,pb)
   assert np.isclose(d1+d2,abs(fct['log_extra_odds']))
   out.append(dict(root=r['root'],source=r['i'],window=r['w'],track=r['k'],goal=r['goal'],signed_test=s-2,base_bits=bb,target_bits=e,read_as=['helpful','harmful'][w],three_probabilities_of_named=[float(x[w]) for x in (ps,pb,pf)],odds_multipliers_original_then_target=[float(np.exp(d1)),float(np.exp(d2))],just_new_target_reaches_original_2x_criterion=bool(d2>=np.log(2)),old_new_keep=[a['keep']['old_process'],a['keep']['full']],future_half_totals=[h[0] for h in r['actual_sums']]))
 write(P/'accepted_witnesses.json',out)
 msg=['# 新判断究竟来自原工况，还是改法产生了不同后果？','','以下列出主组全部三次具名后果判断，不挑例子。逐项使用第三试前写下的概率表，在同一得分条件下先只揭示原法终态，再揭示改法终态。没有再训练或重做一局。概率是模型对“另16次净有益/净有害”的预测，不是原因概率。','','|数字根|判断|只看得分|再看原法终态|再看改后终态|原法/改法对具名解释相对另一解释的赔率乘数|旧→新留用|之后两批16次净效用之和（分批）|','|---|---|---:|---:|---:|---|---|---|']
 for e in out:
  a,b,c=e['three_probabilities_of_named'];v,w=e['odds_multipliers_original_then_target'];old,new=e['old_new_keep'];h1,h2=e['future_half_totals'];msg.append(f"|{e['root']}|{'有益' if e['read_as']=='helpful' else '有害'}|{a:.1%}|{b:.1%}|{c:.1%}|{v:.3f}× / {w:.3f}×|{old} → {new}|{h1:+d} / {h2:+d}|")
 msg+=['','这三次原法和改法的两项终态都相同。只看改法终态相对“已经看见原法终态”的新增赔率证据，没有一次达到本轮原定的两倍。两次实际改为留用的案例，在两批后果中分别为 0/−2 与 −3/−3。并不意味着相同终态永远没用：如果两种解释对“在这个原法终态下，改法仍然相同”的概率本来预报得很不一样，不变也可能有证据。','', '下一轮应检验而非宣布的修订：保留原法终态对工况的更新；把改法额外支持某种后果的证据写成 P(改后终态 | 原法终态, 已付得分, 有益说) / P(改后终态 | 原法终态, 已付得分, 有害说)。再比较模型自己挑选预期能区分两说的合法试法与同成本普通补练。此页不据事后拆账重判本轮结果。']
 with (P/'DIAGNOSIS.md').open('x',encoding='utf8') as g:g.write('\n'.join(msg)+'\n')
