# 同菜单提名与采纳复核
每个挑战者先封存再与 A 同带评分。预计、实测均折算成逃脱次数，破坏为正计数。拒绝行列的是若执行的结果，不加到实际策略收益。Q1 至 Q4 在各自集合内按预测升序分组，不混用分母。三法反事实固定提名与首改，非重训策略。
## dev 同块实修
|估计|集合|根|预计|救回|破坏|实测净增|
|---|---|---|---|---|---|---|
|raw|accepted|178|102.241|48|67|-19|
|raw|accepted_Q4|44|70.760|14|28|-14|
|raw|rejected|11|-0.621|2|8|-6|
|natural|accepted|72|39.096|25|30|-5|
|natural|accepted_Q4|18|27.996|7|14|-7|
|natural|rejected|117|-40.670|25|45|-20|
|typed|accepted|127|25.852|29|48|-19|
|typed|accepted_Q4|31|18.178|8|19|-11|
|typed|rejected|62|-5.485|21|27|-6|
|locked|all|189|101.620|50|75|-25|
|locked|all_rollback|21|24.484|9|10|-1|
|locked|all_samebase|139|52.090|32|43|-11|
|locked|all_newbase|29|25.046|9|22|-13|
|locked|all_familiar|94|49.305|24|46|-22|
|locked|all_held|95|52.315|26|29|-3|
|locked|all_Q1|48|1.304|14|16|-2|
|locked|all_Q2|47|8.860|10|18|-8|
|locked|all_Q3|47|19.013|11|13|-2|
|locked|all_Q4|47|72.443|15|28|-13|
|locked|accepted|178|102.241|48|67|-19|
|locked|accepted_rollback|20|24.484|9|10|-1|
|locked|accepted_samebase|131|52.469|30|36|-6|
|locked|accepted_newbase|27|25.288|9|21|-12|
|locked|accepted_familiar|84|49.709|22|38|-16|
|locked|accepted_held|94|52.532|26|29|-3|
|locked|accepted_Q1|45|2.851|16|9|7|
|locked|accepted_Q2|45|9.720|9|19|-10|
|locked|accepted_Q3|44|18.910|9|11|-2|
|locked|accepted_Q4|44|70.760|14|28|-14|
|locked|rejected|11|-0.621|2|8|-6|
|locked|rejected_rollback|1|-0.001|0|0|0|
|locked|rejected_samebase|8|-0.379|2|7|-5|
|locked|rejected_newbase|2|-0.241|0|1|-1|
|locked|rejected_familiar|10|-0.403|2|8|-6|
|locked|rejected_held|1|-0.217|0|0|0|
|locked|rejected_Q1|3|-0.408|0|0|0|
|locked|rejected_Q2|3|-0.170|0|1|-1|
|locked|rejected_Q3|3|-0.041|0|2|-2|
|locked|rejected_Q4|2|-0.001|2|5|-3|
|locked|all_Q1_yes|37|1.925|12|8|4|
|locked|all_Q1_no|11|-0.621|2|8|-6|
|locked|all_Q2_yes|47|8.860|10|18|-8|
|locked|all_Q2_no|0|0.000|0|0|0|
|locked|all_Q3_yes|47|19.013|11|13|-2|
|locked|all_Q3_no|0|0.000|0|0|0|
|locked|all_Q4_yes|47|72.443|15|28|-13|
|locked|all_Q4_no|0|0.000|0|0|0|

- r 校准：{'usable': 5632, 'roots': 5632, 'local': 1105, 'local_oof': 874, 'local_reserved': 231, 'operations': [91, 837, 177], 'winner': {'local0': 'raw', 'local1': 'raw', 'first0': 'raw', 'first1': 'natural', 'verified0': 'raw', 'verified1': 'raw', 'other0': 'raw', 'other1': 'typed'}}
- s 校准：{'usable': 5631, 'roots': 5632, 'local': 1098, 'local_oof': 874, 'local_reserved': 224, 'operations': [79, 969, 50], 'winner': {'local0': 'raw', 'local1': 'raw', 'first0': 'typed', 'first1': 'typed', 'verified0': 'raw', 'verified1': 'raw', 'other0': 'natural', 'other1': 'raw'}}
- d 校准：{'usable': 5632, 'roots': 5632, 'local': 1091, 'local_oof': 873, 'local_reserved': 218, 'operations': [97, 894, 100], 'winner': {'local0': 'natural', 'local1': 'natural', 'first0': 'typed', 'first1': 'typed', 'verified0': 'raw', 'verified1': 'raw', 'other0': 'raw', 'other1': 'raw'}}
- x 校准：{'usable': 5632, 'roots': 5632, 'local': 1099, 'local_oof': 866, 'local_reserved': 233, 'operations': [153, 875, 71], 'winner': {'local0': 'raw', 'local1': 'raw', 'first0': 'raw', 'first1': 'raw', 'verified0': 'typed', 'verified1': 'natural', 'other0': 'raw', 'other1': 'raw'}}
