"""Compact source table for each paired life and the pooled descriptive results."""
import csv,json
from pathlib import Path
P=Path(__file__).resolve().parent/"run1"
s=json.loads((P/"summary.json").read_bytes()); per=json.loads((P/"by_life.json").read_bytes())
fields=("practice_episodes","practice_steps","charged_episodes","charged_steps","slot1_n","slot2_n",
        "slot2_gain","slot2_loss","slot2_trade","slot2_same","witness_n","witness_changed_action",
        "witness_changed_gain","witness_changed_loss","witness_changed_trade","witness_changed_same",
        "panel_draft_vs_inc_gain","panel_draft_vs_inc_loss","panel_draft_vs_inc_trade","adopt_draft",
        "held_current_n","held_current_both","held_warm_both","held_draft_both","held_installed_both",
        "held_draft_deadline","held_draft_integrity","held_installed_deadline","held_installed_integrity",
        "after_vs_warm_changed_action","after_vs_warm_gain","after_vs_warm_loss","after_vs_warm_trade",
        "after_vs_warm_same","deployed_edit_n","deployed_edit_belief_sum","deployed_edit_direction_sum")
with (P/"comparison.csv").open("x",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f); w.writerow(("source_life","regime","arm",*fields))
    for name,world,rows in [("ALL","both",s["groups"]),*((x["life"],x["world"],x["groups"]) for x in per)]:
        for arm,r in rows.items():w.writerow((name,world,arm,*(r.get(k,0) for k in fields)))

