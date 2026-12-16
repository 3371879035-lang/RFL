# 同菜单提名与采纳复核
每个挑战者先封存再与 A 同带评分。预计、实测均折算成逃脱次数，破坏为正计数。拒绝行列的是若执行的结果，不加到实际策略收益。Q1 至 Q4 在各自集合内按预测升序分组，不混用分母。三法反事实固定提名与首改，非重训策略。
## dev 同块实修
|估计|集合|根|预计|救回|破坏|实测净增|
|---|---|---|---|---|---|---|
|raw|accepted|148|59.564|53|69|-16|
|raw|accepted_Q4|37|43.241|18|18|0|
|raw|rejected|44|-2.856|10|16|-6|
|natural|accepted|67|42.735|14|18|-4|
|natural|accepted_Q4|16|29.557|4|12|-8|
|natural|rejected|125|-48.450|49|67|-18|
|typed|accepted|97|19.442|35|49|-14|
|typed|accepted_Q4|24|13.827|15|19|-4|
|typed|rejected|95|-10.445|28|36|-8|
|locked|all|192|56.709|63|85|-22|
|locked|all_rollback|6|8.809|7|0|7|
|locked|all_samebase|162|39.648|47|68|-21|
|locked|all_newbase|24|8.252|9|17|-8|
|locked|all_familiar|91|22.800|30|53|-23|
|locked|all_held|101|33.909|33|32|1|
|locked|all_Q1|48|-2.849|16|20|-4|
|locked|all_Q2|48|2.419|7|11|-4|
|locked|all_Q3|48|9.905|20|30|-10|
|locked|all_Q4|48|47.233|20|24|-4|
|locked|accepted|148|59.564|53|69|-16|
|locked|accepted_rollback|5|9.034|6|0|6|
|locked|accepted_samebase|127|41.617|44|54|-10|
|locked|accepted_newbase|16|8.914|3|15|-12|
|locked|accepted_familiar|73|23.963|25|39|-14|
|locked|accepted_held|75|35.601|28|30|-2|
|locked|accepted_Q1|37|1.085|12|13|-1|
|locked|accepted_Q2|37|4.516|12|17|-5|
|locked|accepted_Q3|37|10.722|11|21|-10|
|locked|accepted_Q4|37|43.241|18|18|0|
|locked|rejected|44|-2.856|10|16|-6|
|locked|rejected_rollback|1|-0.225|1|0|1|
|locked|rejected_samebase|35|-1.969|3|14|-11|
|locked|rejected_newbase|8|-0.662|6|2|4|
|locked|rejected_familiar|18|-1.163|5|14|-9|
|locked|rejected_held|26|-1.693|5|2|3|
|locked|rejected_Q1|11|-1.780|4|2|2|
|locked|rejected_Q2|11|-0.661|2|12|-10|
|locked|rejected_Q3|11|-0.304|0|0|0|
|locked|rejected_Q4|11|-0.111|4|2|2|
|locked|all_Q1_yes|4|0.007|6|4|2|
|locked|all_Q1_no|44|-2.856|10|16|-6|
|locked|all_Q2_yes|48|2.419|7|11|-4|
|locked|all_Q2_no|0|0.000|0|0|0|
|locked|all_Q3_yes|48|9.905|20|30|-10|
|locked|all_Q3_no|0|0.000|0|0|0|
|locked|all_Q4_yes|48|47.233|20|24|-4|
|locked|all_Q4_no|0|0.000|0|0|0|

- r 校准：{'usable': 5632, 'roots': 5632, 'local': 1078, 'local_oof': 860, 'local_reserved': 218, 'operations': [25, 905, 148], 'winner': {'local0': 'natural', 'local1': 'raw', 'first0': 'typed', 'first1': 'typed', 'verified0': 'raw', 'verified1': 'natural', 'other0': 'raw', 'other1': 'typed'}}
- s 校准：{'usable': 5632, 'roots': 5632, 'local': 1087, 'local_oof': 859, 'local_reserved': 228, 'operations': [27, 959, 101], 'winner': {'local0': 'raw', 'local1': 'raw', 'first0': 'typed', 'first1': 'typed', 'verified0': 'natural', 'verified1': 'natural', 'other0': 'raw', 'other1': 'raw'}}
- d 校准：{'usable': 5632, 'roots': 5632, 'local': 1082, 'local_oof': 865, 'local_reserved': 217, 'operations': [137, 908, 37], 'winner': {'local0': 'raw', 'local1': 'raw', 'first0': 'raw', 'first1': 'raw', 'verified0': 'natural', 'verified1': 'raw', 'other0': 'raw', 'other1': 'raw'}}
- x 校准：{'usable': 5632, 'roots': 5632, 'local': 1063, 'local_oof': 846, 'local_reserved': 217, 'operations': [83, 763, 217], 'winner': {'local0': 'raw', 'local1': 'raw', 'first0': 'typed', 'first1': 'typed', 'verified0': 'raw', 'verified1': 'natural', 'other0': 'raw', 'other1': 'raw'}}
