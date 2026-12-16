# V235: select the applicability and age of experience using real prediction error

This document is written before the new experiment. No parameter training,
pretrained model, hidden task answer, or alteration of V234 is involved.

## 1. The two specific limitations in V234

V234 always measures distance using all coordinates with equal scale, and
always discounts old events with tau=32. Neither choice responds to actual
prediction error. A useful fact may be needlessly separated by an irrelevant
coordinate; a former regularity may remain influential after it stops predicting
actual outcomes. Adding a random applicability head would not solve either
problem in a network whose parameters are not trained.

## 2. A small bank of explicitly programmed reference models

For a numerical observation with d coordinates, use these d+2 scopes: all
coordinates, no coordinates, and each individual coordinate. Cross these with
three memory time constants, 4, 32, and 128 actual events. For the default d=5,
this gives 21 reference models. This finite family is fixed before execution;
there is no task-specific choice of features, change time, or winning model.

For reference model k=(scope m_k, time constant tau_k), event i, and query (x,a):

    K_ki(x,a) = exp(-beta*sum_j m_kj*abs(x_j-x_ij) - age_i/tau_k)
                 * (a.T @ a_i)
    W_ki(x,a) = K_ki(x,a)/(alpha + sum_l K_kl(x,a)).

The alpha mass remains the same explicit zero-value prior as V234, not another
observed event. Scope masks and inverse time constants are actual written
parameter matrices. The actual events remain unique and are shared, not copied
into 21 allegedly independent datasets.

## 3. Predict before seeing the result; use error only after actual execution

Each model predicts the outcome vector from the strictly earlier memory:

    mu_tk(a) = sum_i W_ki(x_t,a)*y_i.

After action a_t is actually executed and outcome y_t is observed, compute:

    loss_tk = mean_f (mu_tk(a_t,f)-y_t,f)^2
    L_(t+1),k = rho*L_tk + (1-rho)*loss_tk,  rho=exp(-1/12).

This is a factual, prequential squared loss, not a correct-action teacher or
the observed task score. Success and failure both supply observations. Multiple
uses of one event ID do not repeat this update. The original prediction is saved
before the new event is inserted. The selection state L changes; neural
parameters do not.

## 4. Derive selection rather than add an approval threshold

Choose a distribution w minimizing a simple finite objective:

    min_(w in simplex) sum_k w_k*L_tk + (1/eta)*KL(w || pi), eta=24.

The Lagrange first-order condition gives:

    w_tk = pi_k*exp(-eta*L_tk) / sum_l pi_l*exp(-eta*L_tl).

The prior pi is uniform over the reference models enabled by a component
condition. A diagonal -eta matrix followed by softmax implements this readout.
The linear error filter has weights [rho,1-rho]. Nothing decides that a model
is permanently forbidden. If recent evidence changes, its weight can rise or
fall again. The recency in L concerns prediction reliability; the recency inside
K concerns which factual transitions form that model's estimate.

For one-hot/bounded outcomes, squared loss targets the conditional mean in
expectation, not each random realization. Finite recent samples can still favor
the wrong model. These weights are predictive allocation weights, NOT causal
probabilities or a Bayesian posterior based on independent repeated evidence.
Using an event as factual memory and as a saved prequential error does not make
it two independent observations. No universal or dynamic regret bound is claimed
for this discounted-loss system.

## 5. Mix transition models before planning

Do not average the already-optimized policies of incompatible models. First
construct one empirical reference kernel:

    P_i(x,a) = sum_k w_tk * W_ki(x,a).
    v_i^1 = g.T @ y_i
    Q_D(x,a) = sum_i P_i(x,a)*v_i^D
    v_i^(d+1) = g.T @ y_i + gamma*(1-terminal_i)*max_b Q_d(x_next_i,b).

Use this same mixed kernel at the query and the stored successor states. Keep
the four-step unroll and actual softmax-plus-uniform exploration of V234. No
confidence veto, fallback, extra penalty, or candidate adoption test is added.
The zero-value prior mass is mixed with the same weights.

Important limitations: relevance is selected from a small hand-written family,
not arbitrary learned semantic features. Reliability is currently shared across
queries, so localized changes and mixed regimes may remain difficult. The
reference models still transfer stored successor states; coarse scopes and
model errors can damage long-range behavior even with good one-step predictions.
These are reasons for testing delayed and localized-change cases, not for
inserting another approval layer.

## 6. One fixed, new experiment

Use fresh world seeds 457,461,463,467,479,487,491,499. Reuse V234's seven task
definitions on these new worlds, and add localized rule reversal (only one
context changes) and stochastic reversal. Rule changes happen in the evaluator
at episode 64; this time, task name and hidden mapping are not model inputs.

Five conditions: unchanged V234; scope adaptation only (tau=32); age adaptation
only (all coordinates); combined adaptation; and the same 21-model bank with
uniform mixing. The last two share both initial weights and model family;
their difference is actual error-driven selection, not merely more models.

128 episodes per run. Total 360 runs, 46,080 episodes, 51,200 actual actions.
No extra candidate trials or evaluation banks are supplied to one condition.
Report all seed/window results, especially post-change first 32 episodes, stable
tasks, and delayed consequences. Preserve negative results. Do not tune the
model bank, eta, rho or time constants after seeing these results.
