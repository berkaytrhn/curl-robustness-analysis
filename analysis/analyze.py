"""Turn the study's logs into the tables and figures for the slides and the report.

    python analysis/analyze.py --runs runs/study --out results
    py -3.11 analysis\analyze.py --runs sync/pod*/study --out results     # the 5 pods, synced here

Reads every run under <runs>/<task>_<agent>/<exp_name>/ (args.json, eval.log, robustness.csv)
and writes into --out:
  learning_curves.csv, learning_curve_<task>.png    clean returns over training, mean +- 95% CI over seeds
  reproduction.csv / .md                            final clean score vs the paper, pass/fail per task
  robustness.csv, robustness_<task>.png             return per corruption level, both agents
  paired_differences.csv / .md                      CURL - ablation per seed, mean +- 95% CI
  config_check.md                                   settings used, and any run that differs
Every number comes from the logs; nothing is typed in by hand except the paper's Table 1 values.
Needs numpy; figures also need matplotlib (skipped with a message if it is missing).
"""
import argparse
import csv
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# CURL paper, Table 1, DMControl500k: mean, std over 10 seeds.
PAPER_500K = {'cartpole': (841.0, 45.0), 'finger': (926.0, 45.0), 'walker': (902.0, 43.0)}
TASK_ORDER = ('cartpole', 'finger', 'walker')
AGENT_ORDER = ('curl', 'ablation')
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
IDENTITY_LEVEL = {'noise': 0.0, 'brightness': 0.0, 'contrast': 1.0, 'occlusion': 0.0}
FAMILY_ORDER = ('noise', 'brightness', 'contrast', 'occlusion')
FAMILY_LABEL = {'noise': 'Gaussian noise sigma', 'brightness': 'brightness shift b',
                'contrast': 'contrast factor c', 'occlusion': 'occluded area of the 84x84 view (%)'}
# Settings that may differ between runs; every other argument must be identical within a task.
PER_RUN_ARGS = {'seed', 'work_dir', 'disable_contrastive'}


def mean_ci(values):
    """Mean and half-width of the 95% t-interval across seeds (n - 1 degrees of freedom)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return float('nan'), float('nan'), 0
    if n == 1:
        return float(values[0]), float('nan'), 1
    t = T_975.get(n - 1, 1.96)
    return float(values.mean()), float(t * values.std(ddof=1) / math.sqrt(n)), n


def expand_roots(patterns):
    """--runs values -> existing folders. Globs are expanded here, so sync/pod*/study works in any shell."""
    roots = []
    for pattern in patterns:
        found = sorted(Path(p) for p in glob.glob(pattern)) or [Path(pattern)]
        roots += [p for p in found if p.is_dir() and p not in roots]
    return roots


def load_runs(roots):
    """Every run under the roots. If one (task, agent, seed) is found more than once (two pods ran it),
    the complete copy is used and the others are listed, so no seed is counted twice."""
    by_key = defaultdict(list)
    for root in roots:
        for run in load_root(root):
            by_key[run['task'], run['agent'], run['seed']].append(run)
    runs = []
    for key in sorted(by_key):
        copies = sorted(by_key[key], key=lambda r: (not r['complete'], -len(r['evals']), str(r['dir'])))
        runs.append(copies[0])
        if len(copies) > 1:
            print('WARNING: %s %s seed %d found %d times; using %s, ignoring %s'
                  % (key + (len(copies), copies[0]['dir'], ', '.join(str(c['dir']) for c in copies[1:]))))
    return runs


def load_root(root):
    runs = []
    for args_path in sorted(Path(root).glob('*/*/args.json')):
        run_dir = args_path.parent
        if run_dir.parent.name.startswith('_'):
            continue  # _moved_aside etc.
        args = json.loads(args_path.read_text(encoding='utf-8'))
        summary = run_dir / 'execution_summary.json'
        evals = []
        if (run_dir / 'eval.log').is_file():
            for line in (run_dir / 'eval.log').read_text(encoding='utf-8').splitlines():
                row = json.loads(line) if line.strip() else {}
                if 'mean_episode_reward' in row:
                    evals.append((int(row['step']) * args['action_repeat'], float(row['mean_episode_reward'])))
        rob = []
        if (run_dir / 'robustness.csv').is_file():
            with open(run_dir / 'robustness.csv', newline='', encoding='utf-8') as f:
                rob = list(csv.DictReader(f))
        runs.append(dict(dir=run_dir, args=args, task=args['domain_name'], seed=int(args['seed']),
                         agent='ablation' if args.get('disable_contrastive') else 'curl',
                         complete=summary.is_file() and json.loads(summary.read_text()).get('completed', False),
                         evals=evals, robustness=rob))
    return runs


def write_csv(path, rows, fields):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_md(path, title, rows, fields, note=''):
    lines = ['# ' + title, '']
    if note:
        lines += [note, '']
    lines += ['| ' + ' | '.join(fields) + ' |', '|' + '---|' * len(fields)]
    lines += ['| ' + ' | '.join(str(r[k]) for k in fields) + ' |' for r in rows]
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def fmt(x, digits=1):
    return '-' if x is None or (isinstance(x, float) and math.isnan(x)) else '%.*f' % (digits, x)


def seed_means(runs, task, agent, family=None, level=None, condition_index=None):
    """{seed: mean return over that seed's episodes} for one condition of the final sweep."""
    out = {}
    for r in runs:
        if r['task'] != task or r['agent'] != agent:
            continue
        rets = [float(x['return']) for x in r['robustness']
                if (condition_index is None or int(x['condition_index']) == condition_index)
                and (family is None or x['family'] == family)
                and (level is None or math.isclose(float(x['level']), level))]
        if rets:
            out[r['seed']] = (float(np.mean(rets)), len(rets))
    return out


def learning_curves(runs, out, plt):
    rows = []
    for task in TASK_ORDER:
        curves = {}
        for agent in AGENT_ORDER:
            per_step = defaultdict(list)
            for r in runs:
                if r['task'] == task and r['agent'] == agent:
                    for env_steps, ret in r['evals']:
                        per_step[env_steps].append(ret)
            for env_steps in sorted(per_step):
                m, ci, n = mean_ci(per_step[env_steps])
                rows.append(dict(task=task, agent=agent, env_steps=env_steps, n_seeds=n,
                                 mean=fmt(m, 2), ci95=fmt(ci, 2)))
                curves.setdefault(agent, []).append((env_steps, m, ci, n))
        if plt and curves:
            fig, ax = plt.subplots(figsize=(6, 4))
            for agent, pts in curves.items():
                x = np.array([p[0] for p in pts]) / 1000
                m = np.array([p[1] for p in pts])
                ci = np.nan_to_num(np.array([p[2] for p in pts]))
                ax.plot(x, m, label='%s (n=%d)' % (agent, max(p[3] for p in pts)))
                ax.fill_between(x, m - ci, m + ci, alpha=0.2)
            paper_m, paper_sd = PAPER_500K[task]
            ax.errorbar([500], [paper_m], yerr=[paper_sd], fmt='k*', capsize=4, label='paper 500k (mean +- std)')
            ax.set(xlabel='environment steps (thousands)', ylabel='episode return', title=task,
                   ylim=(0, 1000))
            ax.legend(loc='lower right')
            fig.tight_layout()
            fig.savefig(out / ('learning_curve_%s.png' % task), dpi=150)
            plt.close(fig)
    write_csv(out / 'learning_curves.csv', rows, ['task', 'agent', 'env_steps', 'n_seeds', 'mean', 'ci95'])


def reproduction(runs, out):
    rows = []
    for task in TASK_ORDER:
        for agent in AGENT_ORDER:
            mine = [r for r in runs if r['task'] == task and r['agent'] == agent]
            if not mine:
                continue
            clean = seed_means(runs, task, agent, condition_index=0)
            if clean:   # proposal v2: the clean condition of the final sweep is the reproduction score
                source, values = 'final sweep, clean', [v[0] for v in clean.values()]
            else:       # until the sweep exists: last learning-curve evaluation (label it as such)
                source, values = 'last learning-curve eval', [r['evals'][-1][1] for r in mine if r['evals']]
            m, ci, n = mean_ci(values)
            paper_m, paper_sd = PAPER_500K[task]
            tol = max(paper_sd, 0.15 * paper_m)
            verdict = '-' if agent != 'curl' or n == 0 else ('PASS' if abs(m - paper_m) <= tol else 'FAIL')
            rows.append(dict(task=task, agent=agent, n_seeds=n, mean=fmt(m), ci95=fmt(ci),
                             paper='%.0f +- %.0f' % (paper_m, paper_sd), tolerance=fmt(tol),
                             reproduced=verdict, complete_runs=sum(r['complete'] for r in mine), source=source))
    fields = ['task', 'agent', 'n_seeds', 'mean', 'ci95', 'paper', 'tolerance', 'reproduced',
              'complete_runs', 'source']
    write_csv(out / 'reproduction.csv', rows, fields)
    write_md(out / 'reproduction.md', 'Reproduction: final clean return vs CURL paper (DMControl500k)', rows,
             fields, 'Reproduced if |mean - paper| <= max(paper std, 15% of paper mean). Mean +- 95% CI over '
                     'seed means (t-distribution). The verdict applies to CURL only.')


def robustness(runs, out, plt):
    rows, diffs = [], []
    conditions = sorted({(int(x['condition_index']), x['family'], float(x['level']))
                         for r in runs for x in r['robustness']})
    for task in TASK_ORDER:
        for ci_index, family, level in conditions:
            per_agent = {}
            for agent in AGENT_ORDER:
                sm = seed_means(runs, task, agent, condition_index=ci_index)
                if not sm:
                    continue
                per_agent[agent] = sm
                sat = [float(x['saturation']) for r in runs if r['task'] == task and r['agent'] == agent
                       for x in r['robustness'] if int(x['condition_index']) == ci_index]
                m, ci, n = mean_ci([v[0] for v in sm.values()])
                rows.append(dict(task=task, agent=agent, condition_index=ci_index, family=family, level=level,
                                 n_seeds=n, episodes_per_seed=min(v[1] for v in sm.values()),
                                 mean=fmt(m, 2), ci95=fmt(ci, 2), saturation=fmt(float(np.mean(sat)), 4)))
            if len(per_agent) == 2:
                seeds = sorted(set(per_agent['curl']) & set(per_agent['ablation']))
                d = [per_agent['curl'][s][0] - per_agent['ablation'][s][0] for s in seeds]
                m, ci, n = mean_ci(d)
                excludes = '-' if math.isnan(ci) else ('yes' if abs(m) > ci else 'no')
                diffs.append(dict(task=task, family=family, level=level, n_pairs=n, mean_diff=fmt(m, 2),
                                  ci_low=fmt(m - ci, 2), ci_high=fmt(m + ci, 2), ci_excludes_zero=excludes))
    if rows:
        write_csv(out / 'robustness.csv', rows, list(rows[0]))
    if diffs:
        write_csv(out / 'paired_differences.csv', diffs, list(diffs[0]))
        write_md(out / 'paired_differences.md', 'Paired differences, CURL minus ablation (same training seed)',
                 diffs, list(diffs[0]), 'Positive = CURL higher. 95% CI over seed-level differences.')
    if plt and rows:
        plot_robustness(rows, out, plt)


def plot_robustness(rows, out, plt):
    for task in TASK_ORDER:
        task_rows = [r for r in rows if r['task'] == task]
        families = [f for f in FAMILY_ORDER if any(r['family'] == f for r in task_rows)]
        if not families:
            continue
        fig, axes = plt.subplots(1, len(families), figsize=(4 * len(families), 3.6), squeeze=False)
        for ax, family in zip(axes[0], families):
            for k, agent in enumerate(AGENT_ORDER):
                pts = [(IDENTITY_LEVEL[family], r) for r in task_rows
                       if r['agent'] == agent and r['family'] == 'clean']
                pts += [(r['level'], r) for r in task_rows if r['agent'] == agent and r['family'] == family]
                if not pts:
                    continue
                pts.sort(key=lambda p: p[0])
                x = np.array([p[0] for p in pts], dtype=float)
                if family == 'occlusion':
                    x = 100 * (x / 84.0) ** 2   # square side in px -> % of the 84x84 view
                x = x + (k - 0.5) * 0.015 * (np.ptp(x) or 1.0)  # nudge agents apart so error bars do not overlap
                m = np.array([float(p[1]['mean']) for p in pts])
                ci = np.array([0.0 if p[1]['ci95'] == '-' else float(p[1]['ci95']) for p in pts])
                ax.errorbar(x, m, yerr=ci, marker='o', capsize=3, label=agent)
            ax.set(xlabel=FAMILY_LABEL[family], ylabel='episode return', ylim=(0, 1000), title=task)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / ('robustness_%s.png' % task), dpi=150)
        plt.close(fig)


def config_check(runs, out):
    lines = ['# Settings used', '']
    for task in TASK_ORDER:
        mine = [r for r in runs if r['task'] == task]
        if not mine:
            continue
        ref = mine[0]['args']
        lines += ['## %s (%d runs)' % (task, len(mine)), '']
        lines += ['| argument | value |', '|---|---|']
        lines += ['| %s | %s |' % (k, ref[k]) for k in sorted(ref) if k not in PER_RUN_ARGS]
        odd = []
        for r in mine[1:]:
            diff = {k: r['args'].get(k) for k in set(ref) | set(r['args'])
                    if k not in PER_RUN_ARGS and r['args'].get(k) != ref.get(k)}
            if diff:
                odd.append('- %s: %s' % (r['dir'].name, diff))
        lines += [''] + (['**Runs that differ:**'] + odd if odd else ['All runs of this task use these settings.'])
        lines += ['']
    (out / 'config_check.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', default=['runs/study'],
                   help='one or more study folders; globs allowed, e.g. sync/pod*/study (default runs/study)')
    p.add_argument('--out', default='results')
    a = p.parse_args()
    roots = expand_roots(a.runs)
    runs = load_runs(roots)
    if not runs:
        sys.exit('No runs found under %s' % ' '.join(a.runs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        print('matplotlib not installed: writing tables only')
    print('Found %d runs (%d complete) under %s' % (len(runs), sum(r['complete'] for r in runs),
                                                     ', '.join(map(str, roots))))
    learning_curves(runs, out, plt)
    reproduction(runs, out)
    robustness(runs, out, plt)
    config_check(runs, out)
    print((out / 'reproduction.md').read_text(encoding='utf-8'))
    print('Tables and figures written to %s' % out)


if __name__ == '__main__':
    main()
