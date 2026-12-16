# V236: conditional reliability of a complete empirical transition

Written before new task execution. Frozen neural parameters; actual events and
their prequential prediction errors are mutable memory, not fitted parameters.

## 1. Repair the object being evaluated

V235 selects a model by squared error of immediate feedback y, then uses that
model for an entire transition (y, next observation, terminal). Equal immediate
outcomes do not identify equal continuation. Use the complete observable tuple

    z = [y/sqrt(f), x_next/sqrt(d), terminal].

The dimensions here are the existing normalized numerical task interface. The
two vector blocks have unit average-coordinate scale. No task answer, hidden
cause, rule-change time, action label or evaluator score is supplied.

Keep the same empirical transition distribution as the planner:

    K_ki(x,a) = exp(-4*||m_k*(x-x_i)||_1-age_i/tau_k)*1[a=a_i]
    P_k(z|x,a) = sum_i K_ki/(alpha+sum K_k) delta(z_i)
                + alpha/(alpha+sum K_k) delta(0).

The zero atom is the existing explicit unknown prior, NOT a real event. Scopes
and time constants are unchanged from V235 (7 scopes x 3 ages). In particular,
the full-coordinate scope can represent joint conditions; no new oracle feature
mask is introduced.

## 2. Score a distribution, not just a point prediction

Before action execution save P_k for each action. When the chosen action
produces actual z_t, use its multivariate energy score:

    ell_tk = sum_i p_ki ||z_i-z_t||_2
             - .5 sum_ij p_ki p_kj ||z_i-z_j||_2.

This compares the whole empirical distribution. For finite first moments, its
expected excess over the true outcome distribution is half their energy
distance, hence nonnegative. A stochastic distribution is not penalized simply
for being dispersed; the second term corrects that. The score does not claim a
cause probability, nor guarantee that a finite-data planner is optimal.

Use the same prediction made BEFORE the result; one actual event produces one
error row. Never score a prediction after inserting its own answer. Future
states and termination now affect reliability; the planner still propagates
each observed transition separately rather than an averaged successor.

## 3. Reliability depends on the current query and action

Replace one global error vector with immutable rows (x_j,a_j,ell_jk) from actual
experience. At query x,a use

    H_j(x,a) = exp(-4*||x-x_j||_1-age_j/12)*1[a=a_j]
    L_k(x,a) = sum_j H_j ell_jk/(alpha+sum_j H_j).

Reliability uses the full observable coordinates, not each candidate's own
mask: an overly coarse model cannot choose its own easier evaluation region.
The zero prior for error supplies the same neutral cold-start state for all
models. This is kernel-local error memory, not a new parameter optimizer.
Different actions and different successor queries receive their own L.

## 4. Equivalent scope descriptions do not receive extra prior votes

For each query/action, group scopes whose distances to every matching-action
past source are exactly identical. For a scope in a group of size c_m, allocate
prior mass 1/c_m. Keep the three age hypotheses equally represented inside a
scope. The normalized readout is

    w_k(x,a) proportional to exp(-24*L_k(x,a))/c_(scope(k)).

It is the minimizer of <w,L> + KL(w||pi)/24. Copies with identical predictions
and error histories have exactly the same total mass as one copy. Grouping is
computed from the actual query and actual past inputs, without task names or
handwritten constant-coordinate rules. This exact grouping deliberately makes
no claim to merge approximately equivalent functions.

## 5. The same conditional model is used throughout planning

    P_i(x,a) = sum_k w_k(x,a) K_ki/(alpha+sum_l K_kl)
    Q_1(x,a) = sum_i P_i(x,a) g.T*y_i
    V_i^(h+1) = g.T*y_i + gamma*(1-d_i)*max_b Q_h(x_next_i,b)
    Q_h(x,a) = sum_i P_i(x,a) V_i^h.

Every successor query has its own conditional allocation. Depth=4, gamma=.95,
softmax temperature=.15, uniform exploration=.15 and prior mass=.1 stay fixed.
No rejection threshold, approval classifier, blacklist, extra penalty or
fallback policy is added. Actual trial actions remain stochastic and failures
are stored normally.

## 6. Neural implementation and finite comparison

Explicit frozen linear/ReLU distance operators, fixed action identities,
written joint-outcome scales, negative-score selector and value readout perform
the computation. Pairwise energy distances and successor input distances are
cached because parameters are fixed. Every nonzero and every zero parameter is
written explicitly; no untrained random head is used.

Eight NEW seeds, nine existing tasks, 128 episodes per run. Six conditions:
unchanged V234, V235 age-only, V235 combined, V236 complete/local, immediate-only
energy/local ablation, and complete/global ablation. All V236 variants have the
same equivalent-scope prior treatment. This is not a comparison with a trained
RL network. Report all variants, all windows and compute cost, not just wins.

Tests first: future-sensitive score; stochastic score optimum; conditional
allocation; duplication invariance; strictly pre-event scoring and frozen
weights; explicit weights/save-load. Then execute the single fixed matrix.
No effect-driven retuning or automatic retry. Old sources and results unchanged.

Limits: reliability remains local observational evidence, not causal discovery;
kernel neighborhoods, the finite scope family and soft state transfer remain
approximations. Joint energy includes observable successor coordinates, so it
can value nuisance-state prediction as well as decision-relevant prediction.
The real online comparison must determine whether this repair helps behavior.

Energy-score source: Gneiting and Raftery (2007), section 5.1, with the loss
sign used here (smaller is better):
https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf
Conditional reliability, scope grouping and this neural program are our design,
not claims made by that paper.
