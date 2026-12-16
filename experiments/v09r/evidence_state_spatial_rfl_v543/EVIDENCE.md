# 同菜单提名与采纳复核
每个挑战者先封存再与 A 同带评分。预计、实测均折算成逃脱次数，破坏为正计数。拒绝行列的是若执行的结果，不加到实际策略收益。Q1 至 Q4 在各自集合内按预测升序分组，不混用分母。三法反事实固定提名与首改，非重训策略。
## dev 同块实修
|估计|集合|根|预计|救回|破坏|实测净增|
|---|---|---|---|---|---|---|
|raw|accepted|94|41.917|14|46|-32|
|raw|accepted_Q4|23|34.080|4|21|-17|
|raw|rejected|83|-12.336|32|32|0|
|natural|accepted|16|10.749|0|0|0|
|natural|accepted_Q4|4|7.932|0|0|0|
|natural|rejected|161|-102.015|46|78|-32|
|typed|accepted|107|23.155|23|27|-4|
|typed|accepted_Q4|26|15.030|1|3|-2|
|typed|rejected|70|-9.435|23|51|-28|
|locked|all|177|29.581|46|78|-32|
|locked|all_rollback|23|6.527|4|12|-8|
|locked|all_samebase|143|16.021|40|51|-11|
|locked|all_newbase|11|7.033|2|15|-13|
|locked|all_familiar|89|23.259|33|52|-19|
|locked|all_held|88|6.322|13|26|-13|
|locked|all_Q1|45|-10.407|28|21|7|
|locked|all_Q2|44|-1.888|5|11|-6|
|locked|all_Q3|44|3.034|5|10|-5|
|locked|all_Q4|44|38.843|8|36|-28|
|locked|accepted|94|41.917|14|46|-32|
|locked|accepted_rollback|8|9.060|2|12|-10|
|locked|accepted_samebase|78|24.620|10|19|-9|
|locked|accepted_newbase|8|8.237|2|15|-13|
|locked|accepted_familiar|50|29.427|9|37|-28|
|locked|accepted_held|44|12.490|5|9|-4|
|locked|accepted_Q1|24|0.697|4|7|-3|
|locked|accepted_Q2|24|2.082|2|1|1|
|locked|accepted_Q3|23|5.059|4|17|-13|
|locked|accepted_Q4|23|34.080|4|21|-17|
|locked|rejected|83|-12.336|32|32|0|
|locked|rejected_rollback|15|-2.533|2|0|2|
|locked|rejected_samebase|65|-8.599|30|32|-2|
|locked|rejected_newbase|3|-1.204|0|0|0|
|locked|rejected_familiar|39|-6.168|24|15|9|
|locked|rejected_held|44|-6.168|8|17|-9|
|locked|rejected_Q1|21|-6.957|6|11|-5|
|locked|rejected_Q2|21|-3.135|22|10|12|
|locked|rejected_Q3|21|-1.730|0|1|-1|
|locked|rejected_Q4|20|-0.515|4|10|-6|
|locked|all_Q1_yes|0|0.000|0|0|0|
|locked|all_Q1_no|45|-10.407|28|21|7|
|locked|all_Q2_yes|6|0.041|1|0|1|
|locked|all_Q2_no|38|-1.929|4|11|-7|
|locked|all_Q3_yes|44|3.034|5|10|-5|
|locked|all_Q3_no|0|0.000|0|0|0|
|locked|all_Q4_yes|44|38.843|8|36|-28|
|locked|all_Q4_no|0|0.000|0|0|0|

- r 校准：{'usable': 5632, 'roots': 5632, 'local': 1110, 'local_holdout': 206, 'operations': [111, 922, 77], 'winner': {'local0': 'typed', 'local1': 'raw', 'first0': 'typed', 'first1': 'typed', 'verified0': 'natural', 'verified1': 'typed', 'other0': 'raw', 'other1': 'raw'}}
- s 校准：{'usable': 5632, 'roots': 5632, 'local': 1106, 'local_holdout': 202, 'operations': [72, 902, 132], 'winner': {'local0': 'raw', 'local1': 'raw', 'first0': 'typed', 'first1': 'typed', 'verified0': 'natural', 'verified1': 'natural', 'other0': 'typed', 'other1': 'raw'}}
- d 校准：{'usable': 5632, 'roots': 5632, 'local': 1166, 'local_holdout': 222, 'operations': [38, 1051, 77], 'winner': {'local0': 'raw', 'local1': 'typed', 'first0': 'typed', 'first1': 'typed', 'verified0': 'natural', 'verified1': 'typed', 'other0': 'typed', 'other1': 'typed'}}
- x 校准：{'usable': 5632, 'roots': 5632, 'local': 1117, 'local_holdout': 211, 'operations': [49, 970, 98], 'winner': {'local0': 'natural', 'local1': 'typed', 'first0': 'raw', 'first1': 'raw', 'verified0': 'natural', 'verified1': 'natural', 'other0': 'natural', 'other1': 'natural'}}
