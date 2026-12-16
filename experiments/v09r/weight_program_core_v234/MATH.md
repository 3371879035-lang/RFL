# V234: a frozen weight program that uses actual experience

Scope decided before the experiment: implement one functioning numerical feedback
network, not another randomly initialized architecture, and not another training
comparison. All parameter tensors are explicitly written and remain fixed. Old
networks, checkpoints and evidence are untouched.

## 1. Computation to write into weights

An actual event is `(id, x, a, y, x_next, terminal)`. `x` is a public numerical
observation, `a` a one-hot action identity, and `y` a vector of observed outcomes.
The current goal `g` reads outcomes with `g.T @ y`; it is not an action label.
This first prototype assumes comparable, scaled observation coordinates and a
fixed finite action vocabulary within a task. It does not encode image/language
semantics or particular task solutions.

Construct a difference layer W = [[I,-I],[-I,I]] and a positive sum readout:

    d(x,z) = beta * sum(ReLU(x-z) + ReLU(z-x)).

Its output is exactly beta times L1 distance (up to floating point arithmetic).
An identity bilinear action readout distinguishes action identities. An identity
outcome projection and bilinear goal readout preserve observed facts and support
goal changes without rewriting the past.

For query `(x,a)` and event i at actual event age age_i:

    k_i(x,a) = exp(-d(x,x_i) - age_i/tau) * (a.T @ a_i)
    w_i(x,a) = k_i(x,a) / (alpha + sum_j k_j(x,a)).

`alpha` is explicit zero-value prior mass, NOT an observed event. Its remaining
mass is reported separately. Kernel support and outcome disagreement are not
calibrated probabilities of causation or confidence intervals. A nearby event
is a model reference, not a command to repeat its action. Recency is a declared
heuristic for changing environments, not a learned or universally correct rule.

## 2. Preserve different outcomes; do not average next states first

Use each observed next state as a separate branch of an empirical model. For a
finite unroll depth D:

    v_i^1 = g.T @ y_i
    Q_d(x,a) = sum_i w_i(x,a) v_i^d
    v_i^(d+1) = g.T @ y_i
                + gamma*(1-terminal_i)*max_b Q_d(x_next_i,b).

The `[1,gamma]` linear layer writes this backup into the network. Attention,
normalization and max pooling are architecture operators. There is no external
Python policy scoring task cases and pretending that it is a neural forward.
Python holds the event memory and unrolls the same neural operators.

This uses actual transition facts rather than regressing historical completed
returns under an old continuation policy into a new policy preference. It is
nonparametric model-based planning, not a newly proved causal inference method.
The max backup can still exploit model errors, especially under partial
observability or unsupported transitions; this experiment must retain failures.

## 3. Act, observe, update memory; do not approve or rewrite parameters

    p(a|x,g,M) = (1-epsilon)*softmax(Q_D(x,a)/temperature) + epsilon/A.

Every real decision is sampled from this exact distribution. Failure does not
ban an action. There is no confidence veto, candidate approval head, fallback
policy chain or gradient update. The next factual event changes M and therefore
the next decision. Re-reading or replaying one event ID does not create another
event. New independent outcomes do remain separate events.

The baseline candidate set is the actual action vocabulary. One selected action
is tested through actual environment interaction; the other actions remain model
predictions. This is NOT a completed paired-intervention cause-discovery system,
nor SLEEP parameter consolidation. The network does not fabricate facts from its
own lookahead.

## 4. Necessary, finite experiment

Seven newly generated numerical task families: contextual choice, continuous
conditions, stochastic outcomes, two-step delayed consequences, unannounced rule
reversal, goal reversal, and hidden context. All task mappings are outside the
network and vary across eight fixed independent world seeds. No old trained
model or Q-star is loaded. Every agent sees only the executed transition.

Four versions of this same program: full, one-step unroll, zero context-distance
weights, and no memory read. These are component ablations, NOT trained RL or
strong learning baselines. They cannot establish superiority over training.

128 episodes per task/seed/version. Delayed tasks have exactly two actions per
episode; other tasks have one. Total: 28,672 episodes / 32,768 actual actions.
First/last 32 episodes and reversal windows 64..95 / 96..127 are reported without
selecting worlds or rerunning to improve results. Independent sample unit is the
world/agent seed, not the number of episodes.

Write explicit weights, check primitive numerical and behavioral properties,
run the matrix once, save all factual events and predictions, then report both
working capabilities and failures. No fitting, gradient descent, cloud use,
automation, game adaptation, or modification of earlier experiments.
