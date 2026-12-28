#!/usr/bin/env python3
"""ADE, detour, minimum distance, time to goal and collisions from the recorded rounds, next to the paper's figures.

ADE: points 1-9 of every prediction (point 0 is the position it starts from) against the human's true positions up to
the end of the round, pooled mean. The paper does not define this; the definition was fixed on the constant velocity
baseline, where it reproduces the paper's curve of scenario 1 within 0.02 m. The lines "ade_no1" and "ade_h2_no1"
leave out the first prediction of each round. This was added after the scored runs because it fits the paper's curves
better; the checks do not use it.
"""
import glob
import json
import os
import sys

import numpy as np

LINES = {1: ((10, 5.8), (0, 5.8)), 2: ((2.5, 0), (2.5, 8)), 3: ((0, 1), (5, 1))}


def ade(preds, truth):
    err = [np.linalg.norm(np.array(q[:2]) - truth[k + i])
           for k, p in enumerate(preds) for i, q in enumerate(p[:10]) if i and k + i < len(truth)]
    return float(np.mean(err)) if err else float('nan')


def metrics(scenario, r):
    robot, human = np.array(r['robot']), np.array(r['human'])
    n = len(robot)
    a, b = (np.array(p, float) for p in LINES[scenario])
    u = (b - a) / np.linalg.norm(b - a)
    w = robot - a
    gap = np.linalg.norm(human - robot[:, None, :], axis=2)
    m = dict(ade=ade([p[0] for p in r['pred']], human[:n, 0]),
             detour=float(np.abs(w[:, 0] * u[1] - w[:, 1] * u[0]).mean()), min_dist=float(gap.min()), n_steps=n - 1)
    if scenario == 2:
        m['ade_h2'] = ade([p[1] for p in r['pred']], human[:n, 1])
    # without the first prediction of the round: for information only, not used by the checks
    for h in range(human.shape[1]):
        m[('ade_no1', 'ade_h2_no1')[h]] = ade([p[h] for p in r['pred'][1:]], human[1:n, h])
    if r['pred_robot'] and r['params']:
        m['ade_robot'] = ade(r['pred_robot'], robot)
    if scenario == 3:
        # robot.py ignores a planned step that ends within 0.5 m of the human ("Bump into human!")
        plans = np.array([p[0][:2] for p in r['plan']]).reshape(-1, 2)
        bump = np.linalg.norm(plans - human[1:n, 0], axis=1) <= 0.5
        m['steps'] = n - 1 if r['end'] == 'goal' else 25  # goal not reached: the limit of the runner
        m['executed_close'] = float((gap[:, 0] < 0.5).any())
        m['collision'] = float(bump.any() or (gap[:, 0] < 0.5).any())
    return m


def main():
    out = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'paper_values.json')) as f:
        paper = json.load(f)
    runs = {}
    for path in sorted(glob.glob(os.path.join(out, 's*_r*.json'))):
        with open(path) as f:
            d = json.load(f)
        name = d['method'] + ('_nowait' if d['scenario'] == 3 and d['wait'] == 'never' else '')
        ms = [metrics(d['scenario'], r) for r in d['rounds']]
        runs.setdefault((d['scenario'], name), []).append(ms)
        bad = [(r['round'], r['end']) for r in d['rounds'] if r['end'] not in ('goal', 'steps')]
        if bad:
            print('note: %s ended early or otherwise: %s' % (os.path.basename(path), bad))
    med, spread, summary = {}, {}, {}
    for (s, name), reps in sorted(runs.items()):
        rounds = min(len(x) for x in reps)
        print('\n== scenario %d, %s, %d repetition(s), %d rounds' % (s, name, len(reps), rounds))
        for key in ('ade', 'ade_no1', 'ade_h2', 'ade_h2_no1', 'ade_robot', 'detour', 'min_dist', 'steps', 'executed_close', 'collision'):
            if key not in reps[0][0]:
                continue
            a = np.array([[m[key] for m in x[:rounds]] for x in reps], float)
            v = np.median(a, axis=0)
            med[s, name, key] = v
            spread[s, name, key] = float((a.max(0) - a.min(0)).max())
            ref = paper[str(s)].get(key.replace('_no1', ''), {}).get(name.replace('_nowait', '').replace('sf_scene', 'sf'))
            print('%-14s ours  %s  mean %.3f  (largest spread over repetitions %.3f)' % (
                key, ' '.join('%5.2f' % x for x in v), np.mean(v), spread[s, name, key]))
            if ref:
                print('%-14s paper %s  mean %.3f' % ('', ' '.join('%5.2f' % x for x in ref), np.mean(ref)))
            summary['s%d/%s/%s' % (s, name, key)] = dict(
                ours=[float(x) for x in v], paper=ref, per_rep_mean=[float(x) for x in a.mean(1)])
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)

    checks = []

    def mean(s, name, key):
        return float(np.mean(med[s, name, key]))

    def add(name, value, ok):
        checks.append(bool(ok))
        print('[demo] %-4s %s: %s' % ('ok' if ok else 'FAIL', name, value))

    print()
    for s in (1, 2):
        if (s, 'atom', 'ade') not in med:
            continue
        a = med[s, 'atom', 'ade']
        if s == 1:
            ref = np.mean(paper['1']['ade']['atom'])
            add('C1 S1 AToM ADE within 30 % of the paper and falling', 'mean %.3f (paper %.3f), round 1 %.3f, last %.3f' % (
                a.mean(), ref, a[0], a[-1]), len(a) == 8 and abs(a.mean() / ref - 1) <= .3 and a[-1] < a[0])
        for other in ('cv', 'sf'):
            if (s, other, 'ade') in med:
                add('C2 S%d AToM ADE below %s' % (s, other), '%.3f / %.3f' % (a.mean(), mean(s, other, 'ade')),
                    a.mean() < mean(s, other, 'ade'))
        for key in ('detour', 'min_dist'):
            ref = np.mean(paper[str(s)][key]['atom'])
            add('C3 S%d AToM %s within 25 %% of the paper' % (s, key), '%.3f (paper %.3f)' % (mean(s, 'atom', key), ref),
                abs(mean(s, 'atom', key) / ref - 1) <= .25)
    if (3, 'atom', 'steps') in med:
        for (s, name, key), v in med.items():
            if key == 'steps':
                print('s3 %s: goal not reached in %d of %d rounds, mean of the others %.2f steps' % (
                    name, (v >= 25).sum(), len(v), v[v < 25].mean()))
        t, c = mean(3, 'atom', 'steps'), int((med[3, 'atom', 'collision'] > 0).sum())
        add('C4 S3 AToM time to goal within 1 step of 11.2, no collision', '%.2f steps, %d collision rounds' % (t, c),
            abs(t - 11.2) <= 1 and c == 0)
        if (3, 'sf', 'steps') in med:
            ts, cs = mean(3, 'sf', 'steps'), int((med[3, 'sf', 'collision'] > 0).sum())
            add('C5 S3 SF has more collisions and is slower than AToM', '%d / %d rounds, %.2f / %.2f steps' % (cs, c, ts, t),
                cs > c and ts > t)
    print('[demo] RESULT: %s (%d of %d checks)' % ('PASS' if checks and all(checks) else 'FAIL', sum(checks), len(checks)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
