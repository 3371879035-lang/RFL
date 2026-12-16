"""Compact tables for the primary policy and pairability comparisons (no model selection)."""
from pathlib import Path
import csv,json
from collections import Counter
E=Path(__file__).resolve().parent
def main():
    r=json.loads((E/'results.json').read_text(encoding='utf8'));di=json.loads((E/'same_lesson_diagnostics.json').read_text(encoding='utf8'))
    read=r['pooled'];lines=[]
    for family in ('U','T'):
        for mode in ('G','C','D','J','S','G3','J3','Geq','Ceq','Deq','Seq','Oeq'):
            arm=family+mode;v=read['policy']['blind/all/'+arm];base=read['policy']['blind/all/Z']
            lines.append([family,mode,*[v[k] for k in ('tasks','flip','better','worse','net')],*[v[k]-base[k] for k in ('both','timely','intact')]])
    def write(n,cols,data):
        with (E/n).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(cols);w.writerows(data)
    write('whole.csv',['acquisition','application','fresh_blind_tasks','actions_changed_vs_Z','better_vs_Z','worse_vs_Z','net_vs_Z','both_delta','timely_delta','intact_delta'],lines)
    lines=[]
    for fam in ('U','T'):
        for k in ('all','true_counterexample'):
            for mode in ('C','D','J'):
                v=di['pooled'][fam+mode+'/'+k];lines.append([fam,mode,k,*[v[z] for z in ('tickets','original_help','original_hurt','gated_help','gated_hurt','mixed_tickets','macro_within_same_ticket_auc','weighted_within_same_ticket_auc','vs_whole_single_better','vs_whole_single_worse')]])
    write('same_lesson.csv',['acquisition','gate','investigations','tickets','single_before_help','single_before_hurt','single_after_help','single_after_hurt','tickets_with_both_signs','within_same_ticket_auc_equal_ticket','within_same_ticket_auc_equal_pair','gated_vs_original_better','gated_vs_original_worse'],lines)
    lines=[]
    for s in r['by_source']:
        for mode in ('Z','O','UG','UC','UD','UJ','US','TG','TC','TD','TJ','TS'):
            n=sum(v['blind'].get(mode,0) for v in s['bouts']) if mode not in ('US','TS') else sum(v['net'] for key,v in s['policy'].items() if key.startswith('blind/') and key.endswith('/'+mode))
            lines.append([s['i'],mode,n])
    write('lineages.csv',['lineage','policy','blind_named_net_vs_Z'],lines)
if __name__=='__main__':main()
