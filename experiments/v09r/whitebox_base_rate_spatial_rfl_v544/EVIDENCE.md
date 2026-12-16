# 同菜单提名与采纳复核
每个挑战者先封存再与 A 同带评分。预计、实测均折算成逃脱次数，破坏为正计数。拒绝行列的是若执行的结果，不加到实际策略收益。Q1 至 Q4 在各自集合内按预测升序分组，不混用分母。三法反事实固定提名与首改，非重训策略。
## dev 同块实修
|估计|集合|根|预计|救回|破坏|实测净增|
|---|---|---|---|---|---|---|
|raw|accepted|127|44.860|109|60|49|
|raw|accepted_Q4|31|34.995|44|30|14|
|raw|rejected|62|-3.027|14|29|-15|
|natural|accepted|62|36.582|32|33|-1|
|natural|accepted_Q4|15|24.581|18|9|9|
|natural|rejected|127|-53.586|91|56|35|
|typed|accepted|91|34.810|51|39|12|
|typed|accepted_Q4|22|21.623|17|6|11|
|typed|rejected|98|-23.819|72|50|22|
|locked|all|189|10.992|123|89|34|
|locked|all_rollback|62|-3.046|20|29|-9|
|locked|all_samebase|75|1.286|56|40|16|
|locked|all_newbase|52|12.752|47|20|27|
|locked|all_familiar|91|1.207|68|42|26|
|locked|all_held|98|9.784|55|47|8|
|locked|all_Q1|48|-18.233|30|20|10|
|locked|all_Q2|47|-5.551|42|30|12|
|locked|all_Q3|47|4.401|33|31|2|
|locked|all_Q4|47|30.375|18|8|10|
|locked|accepted|91|34.810|51|39|12|
|locked|accepted_rollback|17|8.318|14|14|0|
|locked|accepted_samebase|40|9.348|17|17|0|
|locked|accepted_newbase|34|17.144|20|8|12|
|locked|accepted_familiar|40|15.446|24|15|9|
|locked|accepted_held|51|19.365|27|24|3|
|locked|accepted_Q1|23|0.932|19|9|10|
|locked|accepted_Q2|23|4.015|14|23|-9|
|locked|accepted_Q3|23|8.240|1|1|0|
|locked|accepted_Q4|22|21.623|17|6|11|
|locked|rejected|98|-23.819|72|50|22|
|locked|rejected_rollback|45|-11.364|6|15|-9|
|locked|rejected_samebase|35|-8.062|39|23|16|
|locked|rejected_newbase|18|-4.392|27|12|15|
|locked|rejected_familiar|51|-14.238|44|27|17|
|locked|rejected_held|47|-9.580|28|23|5|
|locked|rejected_Q1|25|-12.340|23|14|9|
|locked|rejected_Q2|25|-6.301|8|6|2|
|locked|rejected_Q3|24|-3.652|16|12|4|
|locked|rejected_Q4|24|-1.526|25|18|7|
|locked|all_Q1_yes|0|0.000|0|0|0|
|locked|all_Q1_no|48|-18.233|30|20|10|
|locked|all_Q2_yes|0|0.000|0|0|0|
|locked|all_Q2_no|47|-5.551|42|30|12|
|locked|all_Q3_yes|44|4.435|33|31|2|
|locked|all_Q3_no|3|-0.034|0|0|0|
|locked|all_Q4_yes|47|30.375|18|8|10|
|locked|all_Q4_no|0|0.000|0|0|0|

- r 校准：{'usable': 5629, 'roots': 5632, 'local': 1008, 'local_oof': 1008, 'operations': [260, 485, 263], 'winner': {'local0': 'typed', 'local1': 'typed', 'first0': 'typed', 'first1': 'typed', 'verified0': 'natural', 'verified1': 'typed', 'other0': 'typed', 'other1': 'typed'}}
- s 校准：{'usable': 5629, 'roots': 5632, 'local': 1039, 'local_oof': 1039, 'operations': [105, 750, 184], 'winner': {'local0': 'typed', 'local1': 'natural', 'first0': 'typed', 'first1': 'typed', 'verified0': 'natural', 'verified1': 'typed', 'other0': 'raw', 'other1': 'natural'}}
- d 校准：{'usable': 5629, 'roots': 5632, 'local': 1077, 'local_oof': 1077, 'operations': [368, 610, 99], 'winner': {'local0': 'typed', 'local1': 'typed', 'first0': 'typed', 'first1': 'typed', 'verified0': 'raw', 'verified1': 'raw', 'other0': 'typed', 'other1': 'typed'}}
- x 校准：{'usable': 5629, 'roots': 5632, 'local': 1034, 'local_oof': 1034, 'operations': [280, 508, 246], 'winner': {'local0': 'natural', 'local1': 'raw', 'first0': 'typed', 'first1': 'typed', 'verified0': 'typed', 'verified1': 'typed', 'other0': 'typed', 'other1': 'raw'}}
