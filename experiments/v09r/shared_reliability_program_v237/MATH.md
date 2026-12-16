# V237: shared error evidence with query-conditional emphasis

2026-11-15, before the new task matrix. No neural parameter training.

## 1. The estimation problem, rather than another approval gate

V236 uses a global score or a narrow local score. Its local estimator is

    L_k(q) = sum_j H_j(q) ell_jk / (alpha + sum_j H_j(q)).

The denominator's alpha represents zero error without an observed error row.
When local evidence is weak, differences between candidates disappear. Global
evidence that could distinguish the candidates is not used. Full conditioning,
action matching and a 12-event error clock also leave few effective references
in some delayed-task queries. The preceding trial found this, but did not prove
it explains the entire performance gap.

Keep the complete transition energy score and actual event chronology of V236.
Repair only how these observed scores are retrieved and shared.

## 2. Split each observed error row, do not duplicate it

For current query q=(x,a), source observation/action x_j,a_j and event age_j:

    G_j = exp(-age_j/12)
    s_j(q) = exp(-4*||x-x_j||_1) * 1[a=a_j]
    H_j(q) = G_j*s_j(q)
    R_j(q) = G_j-H_j(q).

H and R partition the weight of the SAME real error row. They are not two
independent datasets or two factual events. H emphasizes related experience;
R is the remaining shared evidence, including other contexts and actions.

Use the bounded shared mass of one full-weight observation (lambda=1):

    m_R = sum_j R_j
    c(q) = lambda / (lambda+m_R)
    b_j(q) = H_j(q) + c(q)*R_j(q)
    W_j(q) = b_j(q)/sum_i b_i(q)
    L_k(q) = sum_j W_j(q)*ell_jk.

For a nonempty history the denominator is positive. No confidence threshold,
sample-count test or policy fallback is used. We do not retain alpha's invented
zero-error mass in this reliability estimator; alpha remains unchanged in the
empirical transition distribution used by all models.

## 3. Derivation and invariants

L_k(q) is the exact minimizer of

    J(u) = .5*sum_j b_j(q)*(u-ell_jk)^2.

Setting dJ/du=0 gives the displayed weighted mean. Equivalently, it combines
the local mean with the complement mean, with complement total mass

    m_shared = lambda*m_R/(lambda+m_R), which is less than lambda.

Local relative emphasis grows continuously with local support. Shared evidence
is not hard-limited in number: all old rows contribute through their G_j. Its
total influence is compressed instead of allowing a large number of unrelated
rows to overwhelm the current condition. Lambda is a declared design constant,
not a calibrated confidence or a fitted Bayesian precision.

For each real event: 0 <= H_j+cR_j <= G_j. Normalized W sums to one; we never
claim the local and shared components as two independent observations. No-match
queries use the shared observed scores because H=0 algebraically. If all history
matches exactly, R=0 and W=G/sum G. If all observed scores are the same constant,
L equals that constant, rather than shrinking toward zero.

The same constants apply to all tasks and all seeds. Rule-change times, task
names, correct actions and evaluator labels are not inputs. Sharing uses the
same recent error clock, not a permanently trusted historical answer.

## 4. Handwritten neural program

Reuse all frozen V236 operators and complete-transition score computation. Add
one explicitly written frozen scalar lambda=1. Override only the error retrieval
and normalization in the read operation. Candidate transition kernels, 21
references, equivalent-scope prior correction, planning depth, gamma, action
temperature and exploration remain unchanged. Memory remains raw factual rows
plus pre-event prediction-error rows; no optimizer or parameter fitting.

The readout remains w_k(q) proportional to exp(-24 L_k(q))/multiplicity_k(q).
Each successor query in planning has its own W and candidate allocation. Exact
duplicate reference descriptions still share prior mass. Weighted inference is
not automatically causal attribution or a guarantee of better task decisions.

## 5. Comparison that can reject this design

Eight fresh seeds and all nine unchanged tasks. 128 episodes/run, six variants:

1. V235 age-only: existing strong fixed-condition reference.
2. V236 joint/global: complete scoring, shared global reliability.
3. V236 joint/local: complete scoring, sparse local reliability + zero prior.
4. V237 local_normalized: local scores with zero prior removed; isolates mere
   score-scale restoration. For an action with no matching past row, all local
   scores are defined as equal zero, like the cold-start control, not a claim of
   observed perfection.
5. V237 fixed_half: normalized local and global error weights mixed equally;
   if the local component is empty, normalize the nonempty evidence weights.
6. V237 shared_local: the partitioned, support-dependent formula above.

All comparisons use real online actions, not just same-history output changes.
The fixed-half control tests whether support dependence helps beyond an arbitrary
constant blend. Local normalization tests whether any apparent gain is just the
removal of alpha-induced dilution. No post-result changes to lambda, candidates,
clocks, tasks, seeds or horizon. Preserve all negative results.

## 6. Remaining scope

This is still observational prediction reliability in normalized numerical
tasks. Similarity, the finite scope family, and the 12-event error clock are
fixed assumptions. Global sharing can transfer bias from another context;
partitioning prevents evidence duplication but does not eliminate that bias.
There is no claim of a universal applicable-history classifier or a trained RL
comparison. The actual interaction matrix determines whether this estimator
improves the current program.
