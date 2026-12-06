"""Run one experiment of the study (proposal v2): train one (task, agent, seed), check the run,
prune its checkpoints, then run the 15-condition robustness sweep on its final checkpoint.

    python run_experiment.py --task cartpole --agent curl --seed 1
    python run_experiment.py --task walker --agent ablation --seed 3 --no_sweep     # training only
    python run_experiment.py --task finger --agent curl --seed 2 --families noise   # sweep: clean + noise
    python run_experiment.py --task cartpole --agent curl --seed 101 --smoke        # short test run
    python run_experiment.py --task cartpole --agent curl --seed 1 --print_command  # starts nothing

Calling it again is safe:
  - a complete training run is skipped;
  - an unfinished one that stopped (crash, stopped pod) is moved to _moved_aside and trained again,
    because training cannot resume;
  - the sweep continues where it stopped.
run_part.py calls run() below once per experiment.

Runs go to runs/study/<task>_<agent>/<exp_name>/ (train.py appends exp_name, which holds the seed).
Exit code: 0 done, 1 failed, 2 needs a person (read the STOP line).
"""
import argparse
import datetime
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Proposal v2, Table 1: 500,000 environment steps per run, evaluation every 10,000 environment steps.
TASKS = {
    'cartpole': dict(task_name='swingup', action_repeat=8, decisions=62500, eval_freq=1250),
    'finger': dict(task_name='spin', action_repeat=2, decisions=250000, eval_freq=5000),
    'walker': dict(task_name='walk', action_repeat=2, decisions=250000, eval_freq=5000),
}
AGENTS = {'curl': [], 'ablation': ['--disable_contrastive']}
COMMON = ['--encoder_type', 'pixel', '--pre_transform_image_size', '100', '--image_size', '84',
          '--frame_stack', '3', '--batch_size', '128', '--replay_buffer_capacity', '10000',
          '--init_steps', '1000', '--num_eval_episodes', '10', '--device', 'cuda',
          '--save_tb', '--save_model', '--timing_log']
SEEDS = (1, 2, 3, 4, 5)
STUDY_ROOT = ROOT / 'runs' / 'study'
SWEEP_ROWS = 15 * 10   # conditions x episode seeds of a full sweep
# --smoke: a few minutes on any GPU, to test the whole path. Never use smoke runs as results.
SMOKE = dict(decisions=1500, eval_freq=500, replay=2000, episodes=2, root=ROOT / 'runs' / 'smoke')
IDLE_SECONDS = 600     # an unfinished run that wrote nothing for this long is treated as stopped
NOT_FINISHED = 'not finished (no completed execution_summary.json)'
DONE, FAILED, NEEDS_PERSON = 0, 1, 2
# Uncommitted changes to tracked files, except STUDY_STATUS.md, which run_part.py rewrites while the study runs.
GIT_CHANGES = ['git', 'status', '--porcelain', '--untracked-files=no', '--', '.', ':(exclude)STUDY_STATUS.md']


def settings(task, smoke):
    s = dict(TASKS[task])
    if smoke:
        s.update(decisions=SMOKE['decisions'], eval_freq=SMOKE['eval_freq'])
    s['expected_evals'] = s['decisions'] // s['eval_freq'] + 1          # step 0 ... plus the final step
    s['step_100k'] = 100000 // s['action_repeat']                        # checkpoint at 100k env steps
    return s


def run_root(task, agent, smoke, base=None):
    """base: another study (or smoke) root, e.g. a pod's folder synced to this computer."""
    return Path(base or (SMOKE['root'] if smoke else STUDY_ROOT)) / ('%s_%s' % (task, agent))


def command(task, agent, seed, smoke=False):
    s = settings(task, smoke)
    cmd = [sys.executable, '-u', str(ROOT / 'train.py'),
           '--domain_name', task, '--task_name', s['task_name'],
           '--action_repeat', str(s['action_repeat']), '--seed', str(seed),
           '--num_train_steps', str(s['decisions']), '--eval_freq', str(s['eval_freq']),
           '--work_dir', str(run_root(task, agent, smoke))] + COMMON + AGENTS[agent]
    if smoke:  # smaller buffer so the smoke test fits on a 16 GB laptop
        i = cmd.index('--replay_buffer_capacity')
        cmd[i + 1] = str(SMOKE['replay'])
    return cmd


def child_env():
    env = dict(os.environ)
    env.setdefault('MUJOCO_GL', 'egl' if sys.platform.startswith('linux') else 'glfw')
    env.setdefault('OMP_NUM_THREADS', '4')       # same as train.py --num_threads 4
    env.setdefault('OPENBLAS_NUM_THREADS', '1')  # rented machines hit thread limits in the pilots
    env.setdefault('MKL_NUM_THREADS', '1')
    env['PYTHONUNBUFFERED'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    return env


def capture(cmd):
    try:
        return subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001 - a record field, never fatal
        return 'unavailable (%s)' % type(e).__name__


def runs_for(root, seed):
    """Run directories under root whose args.json has this seed."""
    found = []
    if root.is_dir():
        for p in sorted(root.iterdir()):
            args = p / 'args.json'
            if args.is_file() and json.loads(args.read_text(encoding='utf-8')).get('seed') == seed:
                found.append(p)
    return found


def read_eval_log(run_dir):
    path = run_dir / 'eval.log'
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return [r for r in rows if 'mean_episode_reward' in r]


def check_run(run_dir, task, agent, smoke):
    """List of problems; an empty list means the run is complete and matches the plan."""
    s, problems = settings(task, smoke), []
    summary = run_dir / 'execution_summary.json'
    if not summary.is_file() or not json.loads(summary.read_text(encoding='utf-8')).get('completed'):
        return [NOT_FINISHED]
    evals = read_eval_log(run_dir)
    if len(evals) != s['expected_evals']:
        problems.append('%d evaluations in eval.log, expected %d' % (len(evals), s['expected_evals']))
    if evals and evals[-1]['step'] != s['decisions']:
        problems.append('last evaluation at step %s, expected %d' % (evals[-1]['step'], s['decisions']))
    for name in ('actor', 'critic'):
        if not (run_dir / 'model' / ('%s_%d.pt' % (name, s['decisions']))).is_file():
            problems.append('missing model/%s_%d.pt' % (name, s['decisions']))
    has_curl_loss = 'curl_loss' in (run_dir / 'train.log').read_text(encoding='utf-8')
    if has_curl_loss != (agent == 'curl'):
        problems.append('curl_loss %s in train.log, wrong for agent %s'
                        % ('present' if has_curl_loss else 'absent', agent))
    return problems


def idle_seconds(paths):
    """Seconds since anything in paths (files, or files directly inside directories) was written."""
    newest = 0.0
    for path in paths:
        if path.is_dir():
            newest = max([newest, path.stat().st_mtime] + [p.stat().st_mtime for p in path.iterdir()
                                                           if p.is_file()])
        elif path.is_file():
            newest = max(newest, path.stat().st_mtime)
    return time.time() - newest


def move_aside(run_dir, root, seed, why):
    """Never delete a run: move it, with the console log of that attempt, to <root>/_moved_aside/."""
    dest = root / '_moved_aside' / ('%s-%s-%s' % (run_dir.name, why, time.strftime('%Y%m%d-%H%M%S')))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run_dir), str(dest))
    console = root / ('console_s%d.log' % seed)
    if console.is_file():
        shutil.move(str(console), str(dest / 'console_attempt.log'))
    print('Moved %s aside to %s' % (run_dir, dest))


def prune_checkpoints(run_dir, task, smoke):
    """Keep only the final checkpoint and the one at 100k environment steps."""
    s = settings(task, smoke)
    keep = {s['decisions'], s['step_100k']}
    freed = 0
    for p in (run_dir / 'model').glob('*_*.pt'):
        step = int(p.stem.rsplit('_', 1)[1])
        if step not in keep:
            freed += p.stat().st_size
            p.unlink()
    if freed:
        print('Pruned checkpoints, kept steps %s, freed %.2f GB' % (sorted(keep), freed / 1e9))


def existing_run(task, agent, seed, smoke, redo, label, restart_unfinished=False):
    """Look at earlier runs of this seed. Returns (complete run_dir or None, exit code or None).
    restart_unfinished: the caller knows nothing else can be training this run (run_part.py's lock)."""
    root = run_root(task, agent, smoke)
    for old in runs_for(root, seed):
        if redo:
            move_aside(old, root, seed, 'redo')
            continue
        problems = check_run(old, task, agent, smoke)
        if not problems:
            return old, None
        if problems != [NOT_FINISHED]:
            print('STOP %s: %s in %s. The run finished but does not match the plan. Look at it, then use '
                  '--redo to move it aside and train again.' % (label, '; '.join(problems), old))
            return None, NEEDS_PERSON
        ended = (old / 'launch.json').is_file()   # written by train() below once train.py has exited
        idle = idle_seconds([old, root / ('console_s%d.log' % seed)])
        if not ended and idle < IDLE_SECONDS and not restart_unfinished:
            print('STOP %s: unfinished run %s was written %.0f s ago, so it is probably still running. '
                  'Wait for it, or stop it and call this again after %d min.'
                  % (label, old, idle, IDLE_SECONDS // 60))
            return None, NEEDS_PERSON
        print('RESTART %s: %s is unfinished (%s). Training cannot resume, so it starts again.'
              % (label, old, 'train.py failed' if ended else 'idle for %.0f min' % (idle / 60)))
        move_aside(old, root, seed, 'unfinished')
    return None, None


def train(task, agent, seed, smoke, label):
    """Run train.py and check the result. Returns (run_dir or None, exit code)."""
    root = run_root(task, agent, smoke)
    if capture(GIT_CHANGES) and not smoke:
        print('WARNING: uncommitted code changes; the recorded commit will not match the code.')
    root.mkdir(parents=True, exist_ok=True)
    cmd = command(task, agent, seed, smoke)
    console_path = root / ('console_s%d.log' % seed)
    record = dict(label=label, command=cmd, started=datetime.datetime.now().isoformat(timespec='seconds'),
                  host=socket.gethostname(), platform=platform.platform(),
                  git_commit=capture(['git', 'rev-parse', 'HEAD']),
                  git_dirty=bool(capture(GIT_CHANGES)),
                  gpu=capture(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,power.limit',
                               '--format=csv,noheader']),
                  env={k: child_env()[k] for k in ('MUJOCO_GL', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')})
    print('START %s\n  %s' % (label, ' '.join(cmd)), flush=True)
    t0 = time.time()
    with open(console_path, 'w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=child_env(), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        rc = proc.wait()
    record.update(returncode=rc, finished=datetime.datetime.now().isoformat(timespec='seconds'),
                  hours=round((time.time() - t0) / 3600, 3))

    found = runs_for(root, seed)
    if len(found) != 1:
        print('FAILED %s: expected one run directory for seed %d in %s, found %d (train.py exit code %d)'
              % (label, seed, root, len(found), rc))
        return None, FAILED
    run_dir = found[0]
    shutil.move(str(console_path), str(run_dir / 'console.log'))
    problems = ['train.py exit code %d' % rc] if rc else check_run(run_dir, task, agent, smoke)
    record['problems'] = problems
    (run_dir / 'launch.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    if problems:
        print('FAILED %s: %s' % (label, '; '.join(problems)))
        return run_dir, FAILED
    print('TRAINED %s in %.2f h -> %s' % (label, record['hours'], run_dir))
    return run_dir, DONE


def sweep(run_dir, families, smoke, label):
    """Paired robustness sweep on the final checkpoint; evaluate_robustness.py skips finished rows."""
    script = ROOT / 'evaluate_robustness.py'
    if not script.is_file():
        print('STOP %s: evaluate_robustness.py is missing (guide Part B), so the sweep cannot run. The '
              'training is saved; call this again once the file exists.' % label)
        return NEEDS_PERSON
    cmd = [sys.executable, '-u', str(script), '--run_dir', str(run_dir)]
    if families:
        cmd += ['--families', families]
    if smoke:
        cmd += ['--episodes', str(SMOKE['episodes'])]
    print('SWEEP %s\n  %s' % (label, ' '.join(cmd)), flush=True)
    rc = subprocess.run(cmd, cwd=ROOT, env=child_env()).returncode
    if rc:
        print('FAILED %s: robustness sweep exit code %d' % (label, rc))
        return FAILED
    return DONE


def run(task, agent, seed, smoke=False, redo=False, do_sweep=True, families=None, prune=True,
        restart_unfinished=False):
    """One experiment from start to end: train, check, prune, sweep. Returns DONE, FAILED or NEEDS_PERSON."""
    label = '%s %s seed %d%s' % (task, agent, seed, ' (smoke)' if smoke else '')
    if smoke and seed in SEEDS:
        print('STOP %s: seeds %s are reserved for the real study; use e.g. 101 for smoke runs.'
              % (label, list(SEEDS)))
        return NEEDS_PERSON
    if not smoke and seed not in SEEDS:
        print('STOP %s: %d is not a study seed %s. Use --smoke for tests, or add the seed to SEEDS first.'
              % (label, seed, list(SEEDS)))
        return NEEDS_PERSON
    run_dir, code = existing_run(task, agent, seed, smoke, redo, label, restart_unfinished)
    if code is not None:
        return code
    if run_dir is not None:
        print('SKIP training %s: already complete in %s' % (label, run_dir))
    else:
        run_dir, code = train(task, agent, seed, smoke, label)
        if code != DONE:
            return code
    if prune:
        prune_checkpoints(run_dir, task, smoke)
    if do_sweep:
        code = sweep(run_dir, families, smoke, label)
        if code != DONE:
            return code
    print('DONE %s -> %s' % (label, run_dir), flush=True)
    return DONE


def progress(run_dir, task, smoke):
    """(fraction of training done, estimated hours of training left) from timing.csv, or (None, None).
    The speed is measured after the warm-up, so it includes the evaluations."""
    path = run_dir / 'timing.csv'
    if not path.is_file():
        return None, None
    rows = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines()[1:]:
        cells = line.split(',')
        try:
            rows.append((int(cells[0]), float(cells[1]), cells[2].strip()))
        except (IndexError, ValueError):
            continue    # header, or a line still being written
    if not rows:
        return None, None
    total = settings(task, smoke)['decisions']
    decision, wall, _ = rows[-1]
    first = next((r for r in rows if r[2] != 'warmup'), None)
    left = None
    if first and decision > first[0]:
        left = (wall - first[1]) / (decision - first[0]) * max(total - decision, 0) / 3600
    return min(decision / total, 1.0), left


def describe(task, agent, seed, smoke=False, base=None):
    """Progress of one experiment (used by run_part.py --status). base: see run_root()."""
    root = run_root(task, agent, smoke, base)
    found = runs_for(root, seed)
    want_evals = settings(task, smoke)['expected_evals']
    want_rows = 15 * SMOKE['episodes'] if smoke else SWEEP_ROWS
    if not found:
        return dict(state='not here', evals='-', last='-', sweep='-', hours='-', problems=[],
                    done=None, left=None)
    run_dir = found[-1]
    problems = check_run(run_dir, task, agent, smoke)
    evals = read_eval_log(run_dir)
    csv_path = run_dir / 'robustness.csv'
    rows = max(0, len(csv_path.read_text(encoding='utf-8').splitlines()) - 1) if csv_path.is_file() else 0
    launch = run_dir / 'launch.json'
    hours = json.loads(launch.read_text(encoding='utf-8')).get('hours', '-') if launch.is_file() else '-'
    done, left = progress(run_dir, task, smoke)
    if not problems:
        state = 'complete' if rows >= want_rows else 'trained'
        done, left = 1.0, 0.0
    elif problems == [NOT_FINISHED]:
        idle = idle_seconds([run_dir, root / ('console_s%d.log' % seed)])
        state = 'running' if not launch.is_file() and idle < IDLE_SECONDS else 'stopped'
    else:
        state = 'PROBLEM'
    return dict(state=state, evals='%d/%d' % (len(evals), want_evals), sweep='%d/%d' % (rows, want_rows),
                hours=hours, problems=problems, done=done, left=left,
                last='%.1f' % evals[-1]['mean_episode_reward'] if evals else '-')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=list(TASKS), required=True)
    p.add_argument('--agent', choices=list(AGENTS), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--smoke', action='store_true', help='short test run under runs/smoke (not seeds 1-5)')
    p.add_argument('--no_sweep', action='store_true', help='train only, no robustness sweep')
    p.add_argument('--families', default=None, help='sweep families, comma list (default: all)')
    p.add_argument('--keep_checkpoints', action='store_true', help='do not prune intermediate checkpoints')
    p.add_argument('--redo', action='store_true', help='move an existing run of this seed aside, train again')
    p.add_argument('--print_command', action='store_true', help='print the train.py command and exit')
    a = p.parse_args()
    if a.print_command:
        print(' '.join(command(a.task, a.agent, a.seed, a.smoke)))
        return 0
    return run(a.task, a.agent, a.seed, smoke=a.smoke, redo=a.redo, do_sweep=not a.no_sweep,
               families=a.families, prune=not a.keep_checkpoints)


if __name__ == '__main__':
    sys.exit(main())
