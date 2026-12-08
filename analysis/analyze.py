"""Turn the study's logs into the tables and figures for the slides and the report.

    python analysis/analyze.py --runs runs/study --out results
    py -3.11 analysis\analyze.py --runs sync/pod*/study --out results     # the 5 pods, synced here

Reads every run under <runs>/<task>_<agent>/<exp_name>/ (args.json, eval.log, train.log, robustness.csv)
and writes into --out:
  learning_curves.csv, learning_curve_<task>.png    clean returns over training, mean +- 95% CI over seeds
  reproduction.csv / .md                            final clean score vs the paper, pass/fail per task
  robustness.csv, robustness_<task>.png             return per corruption level, both agents
  paired_differences.csv / .md                      CURL - ablation per seed, mean +- 95% CI
  contrastive_loss.csv / .md, contrastive_loss.png  sanity check: CURL's InfoNCE loss over training vs
                                                    chance (ln batch size); the ablation must log none
  retention.csv                                     corrupted / clean return, per seed, then mean +- CI
  paired_retention.csv / .md, retention_heatmap.png CURL - ablation retention per condition (same seed)
  aggregate_robustness.csv / .md                    one robustness score per seed: mean retention over a
                                                    family's corrupted conditions (or all 14), paired
  per_seed_<task>.png                               every seed's return under every condition, both agents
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
# Two-sided 95% t quantiles by degrees of freedom (checked against scipy.stats.t.ppf(0.975, df)).
# Up to df 29 so that pooled seed pairs (e.g. 3 tasks x 5 seeds = 15 pairs, df 14) get the right value.
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
         10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
         19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052,
         28: 2.048, 29: 2.045}
IDENTITY_LEVEL = {'noise': 0.0, 'brightness': 0.0, 'contrast': 1.0, 'occlusion': 0.0}
FAMILY_ORDER = ('noise', 'brightness', 'contrast', 'occlusion')
FAMILY_LABEL = {'noise': 'Gaussian noise sigma', 'brightness': 'brightness shift b',
                'contrast': 'contrast factor c', 'occlusion': 'occluded area of the 84x84 view (%)'}
# Figures: one fixed colour per agent in every plot (categorical slots 1 and 2 of the reference palette).
AGENT_COLOR = {'curl': '#257de0', 'ablation': '#f47230'}
AGENT_LABEL = {'curl': 'CURL', 'ablation': 'ablation (no contrastive loss)'}
INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
CURL_LOSS_BIN = 10_000          # environment steps per bin when averaging the logged contrastive loss
# Windows (environment steps, [start, end)) summarised in contrastive_loss.md, after each run's first logged value.
CURL_LOSS_WINDOWS = (('90k-100k', 90_000, 100_000), ('250k-260k', 250_000, 260_000), ('last 50k', 450_000, 500_001))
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
        curl_loss = []   # (environment steps, logged InfoNCE loss); train.log's step counts agent decisions
        if (run_dir / 'train.log').is_file():
            for line in (run_dir / 'train.log').read_text(encoding='utf-8').splitlines():
                row = json.loads(line) if line.strip() else {}
                if 'curl_loss' in row:
                    curl_loss.append((int(row['step']) * args['action_repeat'], float(row['curl_loss'])))
        rob = []
        if (run_dir / 'robustness.csv').is_file():
            with open(run_dir / 'robustness.csv', newline='', encoding='utf-8') as f:
                rob = list(csv.DictReader(f))
        runs.append(dict(dir=run_dir, args=args, task=args['domain_name'], seed=int(args['seed']),
                         agent='ablation' if args.get('disable_contrastive') else 'curl',
                         complete=summary.is_file() and json.loads(summary.read_text()).get('completed', False),
                         evals=evals, curl_loss=curl_loss, robustness=rob))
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
                ax.plot(x, m, color=AGENT_COLOR[agent], lw=2,
                        label='%s (n=%d)' % (AGENT_LABEL[agent], max(p[3] for p in pts)))
                ax.fill_between(x, m - ci, m + ci, color=AGENT_COLOR[agent], alpha=0.18, lw=0)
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
                ax.errorbar(x, m, yerr=ci, marker='o', capsize=3, color=AGENT_COLOR[agent], label=AGENT_LABEL[agent])
            ax.set(xlabel=FAMILY_LABEL[family], ylabel='episode return', ylim=(0, 1000), title=task)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(out / ('robustness_%s.png' % task), dpi=150)
        plt.close(fig)


def conditions_of(runs):
    """[(condition_index, family, level)] of the robustness sweep, in sweep order (0 = clean)."""
    return sorted({(int(x['condition_index']), x['family'], float(x['level'])) for r in runs for x in r['robustness']})


def condition_label(family, level):
    """Short axis label, e.g. 'noise 0.05', 'bright -0.1', 'contr 1.5', 'occl 25%'."""
    if family == 'clean':
        return 'clean'
    if family == 'occlusion':
        return 'occl %.0f%%' % (100 * (level / 84.0) ** 2)   # square side in px -> % of the 84x84 view
    short = {'noise': 'noise', 'brightness': 'bright', 'contrast': 'contr'}.get(family, family)
    return '%s %s' % (short, ('%+g' if family == 'brightness' else '%g') % level)


def contrastive_loss(runs, out, plt):
    """Sanity check of the contrastive objective. CURL's InfoNCE loss should start near chance, ln(batch size)
    (each anchor picks its positive among batch_size keys), and fall; the ablation must log none, because
    the update that computes and logs it is switched off (--disable_contrastive)."""
    rows, summary, panels = [], [], []
    for task in TASK_ORDER:
        curl_runs = sorted((r for r in runs if r['task'] == task and r['agent'] == 'curl'), key=lambda r: r['seed'])
        abl_runs = [r for r in runs if r['task'] == task and r['agent'] == 'ablation']
        if not any(r['curl_loss'] for r in curl_runs):
            continue
        batch = curl_runs[0]['args']['batch_size']   # identical within a task (config_check lists any run that differs)
        chance = math.log(batch)
        seed_bins = {}
        for r in curl_runs:
            bins = defaultdict(list)
            for env_steps, loss in r['curl_loss']:
                bins[max(env_steps - 1, 0) // CURL_LOSS_BIN].append(loss)
            seed_bins[r['seed']] = {k: float(np.mean(v)) for k, v in bins.items()}
        mean_curve = []
        for k in sorted(set().union(*seed_bins.values())):
            m, ci, n = mean_ci([sb[k] for sb in seed_bins.values() if k in sb])
            rows.append(dict(task=task, env_steps_from=k * CURL_LOSS_BIN, env_steps_to=(k + 1) * CURL_LOSS_BIN,
                             n_seeds=n, mean=fmt(m, 4), ci95=fmt(ci, 4), chance=fmt(chance, 4)))
            mean_curve.append(((k + 1) * CURL_LOSS_BIN, m))
        counts = [len(r['curl_loss']) for r in curl_runs]
        srow = dict(task=task, curl_runs=len(curl_runs), entries_per_run='%d-%d' % (min(counts), max(counts)),
                    batch_size=batch, chance=fmt(chance, 3))
        # The first update comes after init_steps decisions (Cartpole: 1000 x action repeat 8 = 8k env steps).
        first = [r['curl_loss'][0] for r in curl_runs if r['curl_loss']]
        m, ci, _ = mean_ci([loss for _, loss in first])
        srow['first logged'] = '%s +- %s (at %dk)' % (fmt(m, 3), fmt(ci, 3), min(s for s, _ in first) // 1000)
        for name, lo, hi in CURL_LOSS_WINDOWS:
            per_run = [float(np.mean([l for s, l in r['curl_loss'] if lo <= s < hi])) for r in curl_runs
                       if any(lo <= s < hi for s, _ in r['curl_loss'])]
            m, ci, n = mean_ci(per_run)
            srow[name] = '-' if n == 0 else '%s +- %s' % (fmt(m, 3), fmt(ci, 3))
        srow['ablation_runs_logging_it'] = '%d of %d' % (sum(bool(r['curl_loss']) for r in abl_runs), len(abl_runs))
        summary.append(srow)
        panels.append((task, batch, chance, seed_bins, mean_curve))
    if not rows:
        return
    write_csv(out / 'contrastive_loss.csv', rows, list(rows[0]))
    write_md(out / 'contrastive_loss.md', 'Sanity check: CURL contrastive (InfoNCE) loss over training', summary,
             list(summary[0]),
             'Chance = ln(batch size): an encoder that has learned nothing scores ln B. `first logged` = mean +- 95% '
             'CI over seeds of each run\'s first logged value (environment step in brackets). Window columns: mean '
             '+- 95% CI over seeds of each run\'s mean logged loss in that window of environment steps. The loss is logged '
             'from a single batch every log_interval agent steps and averaged per episode in train.log, so single '
             'values are noisy. The last column counts ablation runs whose train.log has any curl_loss entry; it '
             'must be 0, since the ablation never runs the contrastive update.')
    if not plt:
        return
    abl = [r for r in runs if r['agent'] == 'ablation']
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.7), sharey=True, squeeze=False)
    for ax, (task, batch, chance, seed_bins, mean_curve) in zip(axes[0], panels):
        for k, (seed, sb) in enumerate(sorted(seed_bins.items())):
            ks = sorted(sb)
            ax.plot([(i + 1) * CURL_LOSS_BIN / 1000 for i in ks], [sb[i] for i in ks], color=AGENT_COLOR['curl'],
                    lw=0.8, alpha=0.35, label='one seed' if k == 0 else None)
        ax.plot([x / 1000 for x, _ in mean_curve], [m for _, m in mean_curve], color=AGENT_COLOR['curl'], lw=2,
                label='CURL, mean of %d seeds' % len(seed_bins))
        ax.axhline(chance, color=INK_2, ls='--', lw=1, label='chance = ln %d = %.2f' % (batch, chance))
        ax.set(yscale='log', title=task, xlabel='environment steps (thousands)')
    axes[0][0].set_ylabel('contrastive (InfoNCE) loss, log scale')
    # Legend in the second panel, below the chance line, where the curves have already dropped under 0.1.
    handles, labels = axes[0][0].get_legend_handles_labels()
    axes[0][min(1, len(panels) - 1)].legend(handles, labels, loc='upper right', bbox_to_anchor=(1, 0.88),
                                            fontsize=8.5)
    fig.text(0.01, 0.01, 'Mean of each %dk-step bin. Ablation runs that logged a contrastive loss: %d of %d.'
             % (CURL_LOSS_BIN // 1000, sum(bool(r['curl_loss']) for r in abl), len(abl)), color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / 'contrastive_loss.png', dpi=150)
    plt.close(fig)


def retention_by_seed(runs, task, agent, conds):
    """{condition_index: {seed: return under the condition / the same seed's clean return}} (final sweep)."""
    clean = seed_means(runs, task, agent, condition_index=0)
    out = {}
    for ci_index, _, _ in conds:
        sm = seed_means(runs, task, agent, condition_index=ci_index)
        out[ci_index] = {s: sm[s][0] / clean[s][0] for s in sm if s in clean and clean[s][0] > 0}
    return out


def retention(runs, out, plt):
    """Robustness relative to each seed's own clean score, so a gap in clean return cannot pass for a gap in
    robustness. Per condition (retention.csv, paired_retention.*) and as one score per seed: the mean retention
    over a family's corrupted conditions or all 14, each condition weighted equally (aggregate_robustness.*)."""
    conds = [c for c in conditions_of(runs) if c[1] != 'clean']
    if not conds:
        return
    per = {(t, a): retention_by_seed(runs, t, a, conds) for t in TASK_ORDER for a in AGENT_ORDER
           if any(r['task'] == t and r['agent'] == a for r in runs)}
    rows, paired, heat = [], [], {}
    for task in TASK_ORDER:
        for ci_index, family, level in conds:
            label = condition_label(family, level)
            for agent in AGENT_ORDER:
                vals = per.get((task, agent), {}).get(ci_index)
                if vals:
                    m, ci, n = mean_ci(list(vals.values()))
                    rows.append(dict(task=task, agent=agent, condition_index=ci_index, family=family, level=level,
                                     condition=label, n_seeds=n, mean=fmt(m, 3), ci95=fmt(ci, 3)))
            c = per.get((task, 'curl'), {}).get(ci_index, {})
            a = per.get((task, 'ablation'), {}).get(ci_index, {})
            seeds = sorted(set(c) & set(a))
            if not seeds:
                continue
            m, ci, n = mean_ci([c[s] - a[s] for s in seeds])
            excludes = '-' if math.isnan(ci) else ('yes' if abs(m) > ci else 'no')
            paired.append(dict(task=task, family=family, level=level, condition=label, n_pairs=n,
                               curl=fmt(np.mean([c[s] for s in seeds]), 3),
                               ablation=fmt(np.mean([a[s] for s in seeds]), 3), mean_diff=fmt(m, 3),
                               ci_low=fmt(m - ci, 3), ci_high=fmt(m + ci, 3), ci_excludes_zero=excludes))
            heat[task, ci_index] = (m, excludes == 'yes')
    if rows:
        write_csv(out / 'retention.csv', rows, list(rows[0]))
    if paired:
        write_csv(out / 'paired_retention.csv', paired, list(paired[0]))
        write_md(out / 'paired_retention.md', 'Retention (corrupted / clean return), CURL minus ablation', paired,
                 list(paired[0]), 'Retention = a seed\'s return under the condition divided by the same seed\'s '
                 'clean return (final sweep, same 10 episode seeds). curl / ablation = mean retention over seeds. '
                 'Positive diff = CURL keeps more of its clean return. 95% t-interval over seed pairs; not '
                 'corrected for the number of rows.')

    groups = [('all', None)] + [(f, f) for f in FAMILY_ORDER]
    agg, pooled = [], defaultdict(lambda: defaultdict(list))

    def agg_row(task, group, n_cond, cs, as_, d):
        cm, cci, _ = mean_ci(cs)
        am, aci, _ = mean_ci(as_)
        m, ci, n = mean_ci(d)
        return dict(task=task, corruptions=group, n_conditions=n_cond, n_pairs=n, curl=fmt(cm, 3),
                    curl_ci95=fmt(cci, 3), ablation=fmt(am, 3), ablation_ci95=fmt(aci, 3), mean_diff=fmt(m, 3),
                    ci_low=fmt(m - ci, 3), ci_high=fmt(m + ci, 3),
                    ci_excludes_zero='-' if math.isnan(ci) else ('yes' if abs(m) > ci else 'no'))

    seed_scores = {}
    for task in TASK_ORDER:
        if (task, 'curl') not in per or (task, 'ablation') not in per:
            continue
        for group, fam in groups:
            idx = [ci_index for ci_index, f, _ in conds if fam is None or f == fam]
            score = {}
            for agent in AGENT_ORDER:
                p = per[task, agent]
                seeds = set.intersection(*(set(p[i]) for i in idx))
                score[agent] = {s: float(np.mean([p[i][s] for i in idx])) for s in seeds}
            seeds = sorted(set(score['curl']) & set(score['ablation']))
            cs = [score['curl'][s] for s in seeds]
            as_ = [score['ablation'][s] for s in seeds]
            d = [score['curl'][s] - score['ablation'][s] for s in seeds]
            agg.append(agg_row(task, group, len(idx), cs, as_, d))
            pooled[group]['curl'] += cs
            pooled[group]['ablation'] += as_
            pooled[group]['diff'] += d
            if group == 'all':
                seed_scores[task] = score
    tasks_done = sorted({r['task'] for r in agg}, key=TASK_ORDER.index)
    if len(tasks_done) > 1:
        for group, fam in groups:
            n_cond = sum(1 for _, f, _ in conds if fam is None or f == fam)
            agg.append(agg_row('all tasks', group, n_cond, pooled[group]['curl'], pooled[group]['ablation'],
                               pooled[group]['diff']))
    if agg:
        write_csv(out / 'aggregate_robustness.csv', agg, list(agg[0]))
        per_seed_lines = ['', '## Per-seed scores (all corrupted conditions)', '',
                          '| task | agent | ' + ' | '.join('seed %d' % s for s in
                                                            sorted(next(iter(seed_scores.values()))['curl'])) + ' |',
                          '|---|---|' + '---|' * len(next(iter(seed_scores.values()))['curl'])] if seed_scores else []
        for task, score in seed_scores.items():
            for agent in AGENT_ORDER:
                per_seed_lines.append('| %s | %s | ' % (task, agent) +
                                      ' | '.join(fmt(score[agent][s], 3) for s in sorted(score[agent])) + ' |')
        write_md(out / 'aggregate_robustness.md', 'Aggregate robustness score per seed (mean retention)', agg,
                 list(agg[0]), 'A seed\'s score = its mean retention (corrupted / clean return) over the '
                 'corrupted conditions of the group, each condition weighted equally; `all` = all 14. '
                 'curl / ablation = mean +- 95% CI over seeds; mean_diff = CURL - ablation, paired by training '
                 'seed. `all tasks` pools the seed pairs of the three tasks (15 pairs, t with 14 df); the tasks '
                 'differ, so read that row as a descriptive summary.')
        with open(out / 'aggregate_robustness.md', 'a', encoding='utf-8') as f:
            f.write('\n'.join(per_seed_lines) + '\n')
    if plt and heat:
        plot_retention_heatmap(heat, conds, out, plt)


def plot_retention_heatmap(heat, conds, out, plt):
    from matplotlib.colors import LinearSegmentedColormap
    tasks = [t for t in TASK_ORDER if any((t, c[0]) in heat for c in conds)]
    grid = np.array([[heat.get((t, c[0]), (np.nan, False))[0] for c in conds] for t in tasks])
    lim = max(0.1, float(np.nanmax(np.abs(grid))))
    cmap = LinearSegmentedColormap.from_list('ablation_curl', [AGENT_COLOR['ablation'], '#efefef', AGENT_COLOR['curl']])
    fig, ax = plt.subplots(figsize=(12, 1.0 + 0.62 * len(tasks)))
    im = ax.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    for i, task in enumerate(tasks):
        for j, c in enumerate(conds):
            m, sig = heat.get((task, c[0]), (np.nan, False))
            if not np.isnan(m):
                ax.text(j, i, ('0.00' if abs(m) < 0.005 else '%+.2f' % m) + ('*' if sig else ''),
                        ha='center', va='center', fontsize=8.5,
                        color=INK, fontweight='bold' if sig else 'normal')
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([condition_label(f, l) for _, f, l in conds], rotation=40, ha='right')
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels(tasks)
    families = [f for _, f, _ in conds]
    for j in range(1, len(families)):
        if families[j] != families[j - 1]:
            ax.axvline(j - 0.5, color='white', lw=3)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label('CURL - ablation', color=INK_2)
    cb.outline.set_visible(False)
    ax.set_title('Retention (corrupted / clean return), CURL minus ablation, paired by seed.  '
                 'Blue: CURL keeps more.  Orange: ablation keeps more.  * 95% CI excludes 0.',
                 loc='left', fontsize=9.5, color=INK_2)
    fig.tight_layout()
    fig.savefig(out / 'retention_heatmap.png', dpi=150)
    plt.close(fig)


def plot_per_seed(runs, out, plt):
    """Every seed's return under every condition, both agents; grey lines join the two agents' runs that share a
    training seed. Shows whether a mean hides a split between seeds that hold up and seeds that collapse."""
    conds = conditions_of(runs)
    for task in TASK_ORDER:
        data = {a: {c[0]: seed_means(runs, task, a, condition_index=c[0]) for c in conds} for a in AGENT_ORDER}
        if not any(data[a].get(0) for a in AGENT_ORDER):
            continue
        seeds = sorted(set().union(*(set(v) for a in AGENT_ORDER for v in data[a].values())))
        jitter = {s: (k - (len(seeds) - 1) / 2) * 0.05 for k, s in enumerate(seeds)}
        offset = {'curl': -0.2, 'ablation': 0.2}
        fig, ax = plt.subplots(figsize=(13, 4.3))
        for j, (ci_index, family, level) in enumerate(conds):
            c, a = data['curl'][ci_index], data['ablation'][ci_index]
            for s in seeds:
                if s in c and s in a:
                    ax.plot([j + offset['curl'] + jitter[s], j + offset['ablation'] + jitter[s]], [c[s][0], a[s][0]],
                            color=AXIS, lw=0.7, zorder=1)
            for agent in AGENT_ORDER:
                v = data[agent][ci_index]
                if not v:
                    continue
                ss = sorted(v)
                ax.scatter([j + offset[agent] + jitter[s] for s in ss], [v[s][0] for s in ss], s=24,
                           color=AGENT_COLOR[agent], edgecolors='white', linewidths=0.6, zorder=3,
                           label=AGENT_LABEL[agent] + ', one seed' if j == 0 else None)
                m = float(np.mean([v[s][0] for s in ss]))
                ax.plot([j + offset[agent] - 0.15, j + offset[agent] + 0.15], [m, m], color=INK, lw=1.6, zorder=4,
                        label='mean over seeds' if j == 0 and agent == 'ablation' else None)
        families = [f for _, f, _ in conds]
        for j in range(1, len(families)):
            if families[j] != families[j - 1]:
                ax.axvline(j - 0.5, color=AXIS, lw=0.8, zorder=0)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([condition_label(f, l) for _, f, l in conds], rotation=40, ha='right')
        ax.set(ylim=(0, 1000), xlim=(-0.6, len(conds) - 0.4), ylabel='return (mean of 10 episodes)')
        ax.grid(axis='x', visible=False)
        ax.set_title('%s: each seed under each condition (grey lines join CURL and ablation runs with the same '
                     'training seed)' % task, loc='left', fontsize=10)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8.5)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(out / ('per_seed_%s.png' % task), dpi=150)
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
        plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': AXIS,
                             'axes.labelcolor': INK, 'axes.titlecolor': INK, 'xtick.color': INK_2,
                             'ytick.color': INK_2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                             'axes.axisbelow': True, 'legend.frameon': False, 'font.size': 10})
    except ImportError:
        plt = None
        print('matplotlib not installed: writing tables only')
    print('Found %d runs (%d complete) under %s' % (len(runs), sum(r['complete'] for r in runs),
                                                     ', '.join(map(str, roots))))
    learning_curves(runs, out, plt)
    reproduction(runs, out)
    robustness(runs, out, plt)
    contrastive_loss(runs, out, plt)
    retention(runs, out, plt)
    if plt:
        plot_per_seed(runs, out, plt)
    config_check(runs, out)
    print((out / 'reproduction.md').read_text(encoding='utf-8'))
    print('Tables and figures written to %s' % out)


if __name__ == '__main__':
    main()
