"""Post-hoc attributions on precomputed paid arms only; no rerun, policy change or refit."""
from results428 import *
def main():
 rr=[]
 for f in sorted((P/'blind1').glob('verified_*.json.gz')):
  for r in json.loads(gzip.open(f,'rt',encoding='utf8').read()):
   if r['stratum']==1 and r['tie'] and r['route']['adaptive']==1:rr.append(r)
 missed=[];changes=[]
 for r in rr:
  a=arm(r,'adaptive')[2];t=arm(r,'fixed_target')[2];z0,z1,z9=[z//16-2 for z in (*r['observed8'],r['observed9'])];hs=[h[0] for h in r['halves']]
  record={'root':r['root'],'i':r['i'],'w':r['w'],'k':r['k'],'u':r['u'],'fixed_target8':z0,'self_contrast8':z1,'common_target9':z9,'self_and_fixed_keep':[a,t],'target_half_sums':hs,'self_minus_fixed_total':int((a-t)*sum(hs))}
  if z0!=0:missed.append(record)
  if a!=t:changes.append(record)
 x=dict(analysis='stored exploratory opportunity decomposition; not a deployment rule',chose_contrast=len(rr),did_not_read_target_score=dict(Counter(str(r['observed8'][0]//16-2) for r in rr)),all_nonzero_omitted_target=missed,decision_changes=changes,missed_positive_joint_total=sum(r['self_minus_fixed_total'] for r in missed if r['fixed_target8']>0),all_change_joint_total=sum(r['self_minus_fixed_total'] for r in changes));save(P/'opportunity.json',x)
 text=['# 换试另一法的机会成本（锁后拆解）','','所有进入本表的两种探针都由不同预先指定的对照在同一扰动上真实运行；模型只读自己所选的结果，另一条数据仅用于下列事后解释，不倒灌。与另收一份训练数据不同，诊断会占用原本可以直接试目标的机会。','',f'主组 {len(rr)} 次自选另一法，未读的固定目标净得分为零 {sum(r["observed8"][0]//16==2 for r in rr)} 次。列出全部 {len(missed)} 次非零，不只列错过好机会的记录。','','|根 / 来源|自选另一法得分|同扰动固定目标得分|共同最终目标确认得分|自选/固定留用|后两批目标净效用之和|自选减固定：32次总差|','|---|---:|---:|---:|---|---|---:|']
 for r in missed:
  a,b=r['self_and_fixed_keep'];p,q=r['target_half_sums'];text.append(f"|{r['root']} / {r['i']}|{r['self_contrast8']:+d}|{r['fixed_target8']:+d}|{r['common_target9']:+d}|{a}/{b}|{p:+d} / {q:+d}|{r['self_minus_fixed_total']:+d}|")
 text+=['',f'只看两例固定目标获得正反馈：后来32次目标累计分别净增7和4，两案自选都没留下，而固定目标都留下。这两案贡献 {x["missed_positive_joint_total"]} 个配对净效用单位；全部 {len(changes)} 个不同决定的总差为 {x["all_change_joint_total"]}。不是说另法永远不值得试，也不能把筛出的两案推断成事故概率；它们具体指出：对“假说类别”的信息增量，与少做一次目标实践的价值，是不同量。','', '对同一条自选路径，单独加入改后终态的条件证据比只读目标计分，多得约0.00124；可见不能把自选落后于固定重试全怪在反馈内容上。下一轮要让模型从已付的真实历史估计“哪一个实验能改变一个会在复验中站得住的决定”，同时把牺牲的一次目标实践列入预测，并保留信息型选择器、固定目标和普通补练。这个修订尚未在本轮验证。']
 with (P/'OPPORTUNITY_COST.md').open('x',encoding='utf8') as f:f.write('\n'.join(text)+'\n')
if __name__=='__main__':main()
