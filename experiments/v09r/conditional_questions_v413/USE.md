# V413 frozen forecasting and inquiry component
Files in feedback413.zip: actor413.py (NumPy only), public413.py (original public trace to features), actor.npz, and this note. This is the new question/forecast component, not a replacement for the inherited simulator, goal, V411 proposal generator, or the rule that the final whole action must be tried on its own task.

Input: a completed ordinary task's public trace (one tuple per tick: observed vector, requested action, delivered action), its public integer goal, its six available conditional edits, indices of its first two paid trials q and s, and their factual 3-component receipts [process-class, delta-utility, delta-goal]. Absolute time, requested and substituted action are preserved. Their observed consequences are allowed because both trials precede the third question.
Output: categorical forecast P(no public state/terminal change or delivered-only, local-state change alone, non-goal utility increase, non-goal utility decrease, goal gain, goal loss) and the expected incremental utility of buying a third trial versus keeping after two. A change of goal takes precedence if several terminal properties change. No simulator, truth tables, or retrospective labels are needed to call it.

Example (array values come from a live task, not fabricated labels):

    from actor413 import Actor, plan, decision, category, post, five
    from public413 import encode
    actor = Actor("actor.npz")
    keys, x = encode(trace, goal, options, q, s, obs_q, obs_s)
    generic, conditional = actor.predict(keys, x)     # 6 x 7 each
    # For the same program in 2..3 scheduled natural probe contexts, then in a target:
    p = plan(probe_rows, target_row, original_third, random_index)
    i = p["indices"]["active"]      # each row: (root, edit_index, generic, conditional)
    # Execute this probe on the actual simulator/environment. No posterior without receipt:
    root, j, G, C = probe_rows[i]
    k = max(0, category(real_probe_receipt) - 1)
    w = post(five(G[j,:6]), five(C[j,:6]))[k]
    ask_for_remembered_edit = decision(p["dg"], p["dc"], w)

The final bit purchases a target trial. It is deliberately not a direct write to the target policy. The full native execution and accounting path in this workspace is run413.py.
