"""Same-situation practice with two actual policy branches, then prospective revision."""
from pathlib import Path
import gzip
import io
import os
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import torch

E = Path(__file__).resolve().parent
ROOT = E.parents[2]
PRE = E.parent / 'verified_action_challenger_v350'
sys.path[:0] = [str(PRE), str(ROOT / 'src')]
import run350 as old
from run350 import p, read, save, log, load, snapshot, timer_x, legacy_tight, second
from rfl_scoped_contrast_feedback_v347 import utility, option
from rfl_verified_action_challenger_v350 import Challenger, forecast
from rfl_paired_revision_learning_v351 import METHODS, Learner, joint_prior, pair_input, value

C = read(E / 'contract.json')
R = E / 'run1'
STAGES = C['stages']
STREAMS = ('T', 'U')
DRAFTS = tuple(m + s for m in METHODS for s in STREAMS)
KEEP = ('K', 'P', 'S', 'O', *(a + str(STAGES[-1]) for a in DRAFTS))

def path_key(t, b):
    return None if b < 0 else (int(t), int(b))

class Study(p.Study):
    stage = old.Study.stage

    def __init__(self, i, f):
        super().__init__(i, io.StringIO())
        self.f = f
        self.seed = C['seed'] + i
        s = self.s
        s.seed = self.seed
        s.arena = old.v.ChangingArena(self.seed)
        s.arena.set_world(s.world)
        s.modes = {}
        self.ids = {}
        for j, (phase, (start, n)) in enumerate(C['banks'].items()):
            bags = [s.arena.allocate(start + h * C['stride'], n, z) for h, z in enumerate(C['zones'])]
            ids = self.ids[phase] = [r for row in zip(*bags) for r in row]
            s.modes.update(zip(ids, old.m.old.prev.prev.old.old.prev.slots(self.seed * 53 + 137 * j, len(ids)), strict=True))
            if phase.endswith('_tight'):
                for r in ids:
                    s.arena.specs[r] = legacy_tight(s.arena.specs[r])
        for name in ('N', 'W'):
            load(self.proposers[name].net, p.R / f'{i}_actor_{name}.npz')
        load(self.timers['A'].net, p.R / f'{i}_A_4608.npz')
        self.prior350 = Challenger(self.seed, old.C['lr'])
        load(self.prior350.net, old.R / f'{i}_A_{old.LAST}.npz')
        self.kept349 = read(p.R / f'{i}.json')['keep']['A']
        self.heads = {a: Learner(a[0], self.seed, C['lr']) for a in DRAFTS}
        self.bill = {a: Counter() for a in STREAMS}
        self.rng = np.random.default_rng(self.seed * 67 + 1)
        log(f, 'origin', i=i, seed=self.seed, world=s.world, kept349=self.kept349,
            trainable=sum(q.numel() for q in self.heads['DT'].net.parameters()))

    def plan(self, st, slot, coins, models):
        x, lp = st['f']
        b, k = st['b'], st['k']
        a, c, y = self.prior350.table(x, lp)
        pu, _, nominee, _ = forecast(a, c, y, k, b)
        inc = pu > 0
        default = np.where(inc, b, -1)
        q = joint_prior(a, y, nominee, inc)
        d0 = value(q)
        rec = dict(primary=b.tolist(), nominal=k.tolist(), incumbent=default.tolist(), nominee=nominee.tolist())
        if coins is not None:
            rnd = np.array([second(int(b0), int(k0))[bit] for b0, k0, bit in zip(b, k, coins)])
            rec['random'] = rnd.tolist()
            qU = joint_prior(a, y, rnd, inc)
            return rec, dict(T=(pair_input(x, nominee, inc, q), q), U=(pair_input(x, rnd, inc, qU), qU))
        xx = pair_input(x, nominee, inc, q)
        pred = {'O': d0}
        pred.update({a: value(model.predict(xx, q)) for a, model in models.items()})
        decisions = {a: np.where(val > 0., nominee, default).tolist() for a, val in pred.items()}
        decisions['P'] = (b if slot == 0 else np.where(st['adv'] > 0, b, -1)).tolist()
        decisions['S'] = default.tolist()
        rec.update(choices=decisions, delta={a: z.tolist() for a, z in pred.items()})
        return rec, None

    def start(self, phase, ids, practice, models=None):
        ep, op, k, x, h, p0, g = self.open(ids)
        st = self.stage(0, x, h, p0, k, g)
        t = self.timers['A'].guess(timer_x(x, h, g, st['b'], st['q']))[0] - 1
        bits = self.rng.integers(2, size=len(ids)) if practice else None
        e, xe = self.plan(st, 0, bits, models)
        older = [option(v0)[0] for v0 in self.early_choices([dict(ko=k0) for _, k0 in op], x)] if not practice and self.kept349 == 'K' else None
        log(self.f, 'open', ph=phase, ids=ids, op=op, goal=g.tolist(), slot=t.tolist(), early=e,
            bits=None if bits is None else bits.tolist(), older=older)
        used = np.flatnonzero(t >= 0) if practice else np.arange(len(ids))
        arr, k1, X = self.reached([ep[j] for j in used], [op[j] for j in used])
        st = self.stage(1, X, h[used], p0[used], k1, g[used])
        l, xl = self.plan(st, 1, None if bits is None else bits[used], models)
        log(self.f, 'arrive', ph=phase, ids=[ids[j] for j in used], obs=arr, late=l)
        return ep, op, g, t, used, arr, (e, l), (xe, xl), older

    def train(self, ids, count):
        ep, op, g, ts, used, arr, plans, features, _ = self.start('practice', ids, True)
        batch = {s: [[], [], [], [], []] for s in STREAMS}
        for q, j in enumerate(used):
            r, t = ids[j], int(ts[j])
            j0 = j if t == 0 else q
            a = plans[t]
            b, c, d = (a[k][j0] for k in ('primary', 'nominee', 'random'))
            own = a['incumbent'][j0] >= 0
            ref = self.path(r, 'practice', None, ep[j], op[j], arr[q])
            done = {u: self.extra(r, 'practice', (t, u), op[j], arr[q], ref) for u in sorted({b, c, d})}
            yi = utility(ref[0], done[b][0], g[j]) if own else 0
            for s, u in zip(STREAMS, (c, d)):
                xp, prior = features[t][s]
                yc = utility(ref[0], done[u][0], g[j])
                for l, v in zip(batch[s], (xp[j0], prior[j0], yi, yc, own)):
                    l.append(v)
                self.bill[s].update(episodes=3, steps=ref[1] + done[b][1] + done[u][1])
        data = {s: [np.array(v) for v in batch[s]] for s in STREAMS}
        loss = {a: head.learn(*data[a[1]], C['steps'], C['batch']) for a, head in self.heads.items()}
        log(self.f, 'fit', count=count, pairs=len(used), bill=self.bill, loss=loss)
        if count in STAGES:
            for a, head in self.heads.items():
                snapshot(head.net, R / f'{self.i}_{a}_{count}.npz')

    def evaluate(self, kind):
        models = {}
        for t in (STAGES[1:] if kind == 'held' else STAGES[-1:]):
            for a in DRAFTS:
                net = Learner(a[0], self.seed, C['lr'])
                load(net.net, R / f'{self.i}_{a}_{t}.npz')
                models[a + str(t)] = net
        total = Counter()
        for tier in ('near', 'tight'):
            ph = kind + '_' + tier
            ids = self.ids[ph]
            ep, op, g, ts, _, arr, (e, l), _, older = self.start(ph, ids, False, models)
            for j, r in enumerate(ids):
                t = int(ts[j])
                ref = self.path(r, ph, None, ep[j], op[j], arr[j])
                picks = {a: None for a in ('S', 'P', 'O', *models)}
                required = set()
                if t >= 0:
                    m = (e, l)[t]
                    picks = {a: path_key(t, d[j]) for a, d in m['choices'].items()}
                    required = {(t, m[a][j]) for a in ('primary', 'nominee')}
                picks['K'] = (p.playkey(0, older[j]) if older is not None else picks['P']) if self.kept349 != 'B' else None
                keys = sorted(({v for v in picks.values() if v is not None}) | required)
                facts = {None: ref, **{k: self.extra(r, ph, k, op[j], arr[j], ref) for k in keys}}
                if kind == 'validation':
                    for a in KEEP:
                        total[a] += utility(ref[0], facts[picks[a]][0], g[j])
        if kind == 'validation':
            self.keep = max(KEEP, key=total.get)
            log(self.f, 'keep', values=total, keep=self.keep)

    def run(self):
        rr = [r for row in zip(self.ids['practice_near'], self.ids['practice_tight']) for r in row]
        for k in range(0, len(rr), C['block']):
            self.train(rr[k:k+C['block']], k + C['block'])
        self.evaluate('validation')
        self.evaluate('held')
        result = dict(i=self.i, world=self.s.world, keep=self.keep, bill=self.bill, cost=self.cost)
        log(self.f, 'end', **result)
        return result

def work(i):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R / f'{i}.jsonl.gz', 'xt', encoding='utf8', compresslevel=1) as f:
            y = Study(i, f).run()
        save(R / f'{i}.json', y)
        print('done', i, y['cost'], flush=True)
    except Exception:
        (R / f'{i}_failure.txt').write_text(traceback.format_exc(), encoding='utf8')
        raise

def main():
    assert read(old.R / 'exit.json')['complete']
    R.mkdir()
    start = time.monotonic()
    pinned = [Path(__file__), E / 'contract.json', E / 'MODEL.md', E / 'test_model.py',
              ROOT / 'src/rfl_paired_revision_learning_v351/__init__.py',
              old.R / 'exit.json', *(ROOT / q for q in read(old.R / 'start.json')['pins'])]
    for i in C['sources']:
        pinned.append(old.R / f'{i}_A_{old.LAST}.npz')
    save(R / 'start.json', dict(utc=old.m.utc(), pins={q.relative_to(ROOT).as_posix(): old.v.digest(q) for q in pinned}))
    ok = False
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:
            list(pool.map(work, C['sources']))
        ok = True
    finally:
        done = [i for i in C['sources'] if (R / f'{i}.json').exists()]
        cost = Counter()
        for i in done:
            cost.update(read(R / f'{i}.json')['cost'])
        ok = ok and done == C['sources'] and cost['episodes'] <= C['max_episodes'] and cost['steps'] <= C['max_steps']
        save(R / 'exit.json', dict(complete=ok, done=done, cost=cost, seconds=time.monotonic()-start, utc=old.m.utc()))
    assert ok

if __name__ == '__main__':
    main()
