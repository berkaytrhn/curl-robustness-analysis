"""CURL timing pilots for the CMP620 proposal runtime budget.

Implements CURL_pilot_todo.md. It measures per-unit costs only: no totals, no
extrapolation. Run the steps one at a time, in this order, with the project venv:

    python proposal_test.py inspect                                # todo 1
    python proposal_test.py verify                                 # todo 3-4
    python proposal_test.py pilot --task cartpole --agent curl     # todo 5-7, run 6x
    python proposal_test.py corruption                             # todo 7b
    python proposal_test.py summary                                # todo 6, 8 + checkpoint export
    python proposal_test.py status                                 # what is done, what is next

Everything is written to pilot_timing/. Every invocation, child command, retry
and stop is appended to pilot_timing/run_log.jsonl, and every training run's
console output is kept next to its outputs (console.log).

Exit codes: 0 = done, 2 = STOP AND ASK (a todo stop condition was hit),
1 = unexpected error (also logged).
"""
import argparse
import csv
import ctypes
import datetime
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ['MUJOCO_GL'] = 'glfw'  # same as scripts/train.ps1

OUT = ROOT / 'pilot_timing'
RUN_LOG = OUT / 'run_log.jsonl'
STATE = OUT / 'state.json'
LAUNCHER = ROOT / 'scripts' / 'train.ps1'
BRANCH = 'pilot-timing'
PILOT_SEED = 101  # seeds 1-5 and 10001-10010 are reserved for the real runs

# Expected configuration (todo table)
EXPECTED_TASKS = {  # task: (task_name, action_repeat, decisions per eval episode)
    'cartpole': ('swingup', 8, 125),
    'finger': ('spin', 2, 500),
    'walker': ('walk', 2, 500),
}
EXPECTED_COMMON = dict(batch_size=128, replay_buffer_capacity=10000, frame_stack=3,
                       pre_transform_image_size=100, image_size=84, num_eval_episodes=10)
AGENTS = ('curl', 'ablation')

VERIFY_DECISIONS = 300          # after warm-up
PILOT_DECISIONS = 4000          # after warm-up
WINDOW = (2000, 4000)           # t_dec window, after warm-up: [w+2000, w+4000)

RAM_LIMIT_PERCENT = 90.0
PILOT_LIMIT_S = 30 * 60
PLAN_LIMIT_S = 2 * 3600

# Proposal Section 5b: the 14 corrupted conditions (clean is the reproduction itself).
CORRUPTIONS = [('noise', 0.02), ('noise', 0.05), ('noise', 0.10),
               ('brightness', -0.20), ('brightness', -0.10), ('brightness', 0.10), ('brightness', 0.20),
               ('contrast', 0.50), ('contrast', 0.75), ('contrast', 1.25), ('contrast', 1.50),
               ('occlusion', 27), ('occlusion', 42), ('occlusion', 53)]

# Files whose committed state must be what runs (so the recorded commit is the code).
CODE_FILES = ['train.py', 'curl_sac.py', 'utils.py', 'encoder.py', 'logger.py', 'video.py',
              'proposal_test.py', 'save_checkpoints.py', 'scripts/train.ps1']


class Stop(Exception):
    """A todo stop condition: stop and ask before doing anything else."""


# --------------------------------------------------------------------------- records

def now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def log_event(event, **fields):
    OUT.mkdir(exist_ok=True)
    with open(RUN_LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=now(), event=event, **fields)) + '\n')


def read_log():
    if not RUN_LOG.is_file():
        return []
    return [json.loads(line) for line in RUN_LOG.read_text(encoding='utf-8').splitlines() if line.strip()]


def load_state():
    if STATE.is_file():
        return json.loads(STATE.read_text(encoding='utf-8'))
    return dict(machine_seconds=0.0)


def add_machine_time(seconds):
    state = load_state()
    state['machine_seconds'] = state.get('machine_seconds', 0.0) + seconds
    OUT.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding='utf-8')
    return state['machine_seconds']


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2), encoding='utf-8')


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


# --------------------------------------------------------------------------- system checks

def ram_percent():
    """Used system RAM in percent (Windows API, no extra packages)."""
    if os.name == 'nt':
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return 100.0 * (1.0 - stat.ullAvailPhys / stat.ullTotalPhys)
    try:
        info = dict(line.split(':', 1) for line in open('/proc/meminfo'))
        total = float(info['MemTotal'].split()[0])
        avail = float(info['MemAvailable'].split()[0])
        return 100.0 * (1.0 - avail / total)
    except (OSError, KeyError, ValueError):
        return None


def git(*args):
    result = subprocess.run(['git', *args], cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    return result.stdout.strip()


def git_info():
    return dict(branch=git('rev-parse', '--abbrev-ref', 'HEAD'), commit=git('rev-parse', 'HEAD'))


def preflight():
    """Checks before any step that runs something. Raises Stop on a rule violation."""
    info = git_info()
    if info['branch'] != BRANCH:
        raise Stop('Current git branch is %r; the rules require %r.' % (info['branch'], BRANCH))
    dirty = git('status', '--porcelain', '--', *CODE_FILES)
    if dirty:
        raise Stop('Uncommitted changes in code files:\n%s\nCommit them first, so the recorded '
                   'commit is exactly the code that runs.' % dirty)
    venv = (ROOT / '.venv').resolve()
    if Path(sys.prefix).resolve() != venv:
        raise Stop('Not running in the project venv (%s). Use .\\.venv\\Scripts\\python.exe.' % venv)
    ram = ram_percent()
    if ram is not None and ram > RAM_LIMIT_PERCENT:
        raise Stop('System RAM is already at %.1f%% (> %.0f%%). Close other programs first.'
                   % (ram, RAM_LIMIT_PERCENT))
    used = load_state().get('machine_seconds', 0.0)
    if used > PLAN_LIMIT_S:
        raise Stop('The plan has used %.1f min of machine time (> %d min).' % (used / 60, PLAN_LIMIT_S // 60))
    return info


# --------------------------------------------------------------------------- configuration

def launcher_config():
    """Parse scripts/train.ps1 so the pilots use exactly the real-run arguments."""
    text = LAUNCHER.read_text(encoding='utf-8')

    def grab(pattern):
        m = re.search(pattern, text)
        if not m:
            raise Stop('Cannot find %r in %s; the launcher changed.' % (pattern, rel(LAUNCHER)))
        return m.group(1)

    line = grab(r'(train\.py[^\r\n]*)')
    return dict(
        tasks=dict(re.findall(r"(\w+)\s*=\s*'(\w+)'", grab(r'\$tasks\s*=\s*@\{([^}]*)\}'))),
        repeats={k: int(v) for k, v in re.findall(r'(\w+)\s*=\s*(\d+)', grab(r'\$repeats\s*=\s*@\{([^}]*)\}'))},
        replay_buffer_capacity=int(grab(r'\[int\]\$ReplayCapacity\s*=\s*(\d+)')),
        device=re.search(r'--device\s+(\w+)', line).group(1) if '--device' in line else 'auto',
        batch_size=int(grab(r'--batch_size\s+(\d+)')),
        eval_freq=int(grab(r'--eval_freq\s+(\d+)')),
        num_eval_episodes=int(grab(r'--num_eval_episodes\s+(\d+)')),
        save_tb='--save_tb' in line, save_model='--save_model' in line, save_video='--save_video' in line,
        launcher_line=line,
    )


def train_defaults():
    import train
    saved = sys.argv
    sys.argv = ['train.py']
    try:
        return vars(train.parse_args())
    finally:
        sys.argv = saved


def effective_config():
    """train.py defaults overridden by the launcher, per task, plus the eval episode length."""
    import dmc2gym
    defaults = train_defaults()
    lc = launcher_config()
    tasks = {}
    for task in EXPECTED_TASKS:
        if task not in lc['tasks'] or task not in lc['repeats']:
            raise Stop('Task %s is missing from %s.' % (task, rel(LAUNCHER)))
        env = dmc2gym.make(domain_name=task, task_name=lc['tasks'][task], seed=PILOT_SEED,
                           visualize_reward=False, from_pixels=True,
                           height=defaults['pre_transform_image_size'],
                           width=defaults['pre_transform_image_size'],
                           frame_skip=lc['repeats'][task])
        obs = env.reset()
        episode_decisions = env._max_episode_steps
        env.close()
        tasks[task] = dict(
            task_name=lc['tasks'][task], action_repeat=lc['repeats'][task],
            decisions_per_eval_episode=episode_decisions,
            observation_shape=list(obs.shape),
            batch_size=lc['batch_size'], replay_buffer_capacity=lc['replay_buffer_capacity'],
            frame_stack=defaults['frame_stack'],
            pre_transform_image_size=defaults['pre_transform_image_size'],
            image_size=defaults['image_size'], num_eval_episodes=lc['num_eval_episodes'],
            init_steps=defaults['init_steps'])
    return dict(tasks=tasks, launcher=lc, train_defaults=defaults)


def compare_config(cfg):
    problems = []
    for task, (task_name, repeat, episode) in EXPECTED_TASKS.items():
        got = cfg['tasks'][task]
        expected = dict(EXPECTED_COMMON, task_name=task_name, action_repeat=repeat,
                        decisions_per_eval_episode=episode)
        for key, value in expected.items():
            if got[key] != value:
                problems.append('%s: %s is %r, expected %r' % (task, key, got[key], value))
    lc = cfg['launcher']
    if not lc['save_model']:
        problems.append('launcher does not pass --save_model (needed for verification and t_load)')
    if lc['device'] != 'cuda':
        problems.append('launcher device is %r, expected cuda' % lc['device'])
    return problems


def write_env_info(path):
    import torch
    lines = ['# Environment for the CURL timing pilots', 'recorded: %s' % now(),
             'git: %s' % json.dumps(git_info()),
             'python: %s' % sys.version.replace('\n', ' '), 'executable: %s' % sys.executable,
             'platform: %s' % platform.platform(), 'MUJOCO_GL: %s' % os.environ.get('MUJOCO_GL'),
             'torch: %s, CUDA runtime: %s, cuDNN: %s' % (
                 torch.__version__, torch.version.cuda, torch.backends.cudnn.version()),
             'torch GPU: %s' % (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')]
    smi = shutil.which('nvidia-smi')
    if smi:
        q = subprocess.run([smi, '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines.append('nvidia-smi (name, driver, memory): %s' % q.stdout.strip())
    else:
        lines.append('nvidia-smi: not found on PATH')
    ram = ram_percent()
    lines.append('system RAM used at recording: %s' % ('%.1f%%' % ram if ram is not None else 'unknown'))
    freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    lines += ['', '# pip freeze', freeze.stdout.strip(), '']
    Path(path).write_text('\n'.join(lines), encoding='utf-8')
    return torch.cuda.is_available()


# --------------------------------------------------------------------------- running train.py

def train_command(task, agent, decisions_after_warmup, work_dir, cfg, eval_overrides=None, extra=()):
    """The launcher's arguments; only seed, length, evaluation and output dir change."""
    lc, t = cfg['launcher'], cfg['tasks'][task]
    ev = dict(eval_freq=lc['eval_freq'], num_eval_episodes=lc['num_eval_episodes'])
    ev.update(eval_overrides or {})
    cmd = [sys.executable, '-u', 'train.py',
           '--domain_name', task, '--task_name', t['task_name'],
           '--action_repeat', str(t['action_repeat']), '--seed', str(PILOT_SEED),
           '--device', lc['device'],
           '--num_train_steps', str(t['init_steps'] + decisions_after_warmup),
           '--eval_freq', str(ev['eval_freq']), '--num_eval_episodes', str(ev['num_eval_episodes']),
           '--batch_size', str(lc['batch_size']),
           '--replay_buffer_capacity', str(lc['replay_buffer_capacity'])]
    for flag in ('save_tb', 'save_model', 'save_video'):
        if lc[flag]:
            cmd.append('--' + flag)
    cmd += ['--work_dir', rel(work_dir)]
    if agent == 'ablation':
        cmd.append('--disable_contrastive')
    cmd += list(extra)
    return cmd


def run_watched(cmd, work_dir, label, limit_s):
    """Run one child process with the RAM / time watchdog; tee output to console.log."""
    work_dir.mkdir(parents=True, exist_ok=True)
    console = work_dir / 'console.log'
    env = dict(os.environ, MUJOCO_GL='glfw', CUDA_VISIBLE_DEVICES='0', PYTHONIOENCODING='utf-8')
    cmdline = subprocess.list2cmdline(cmd)
    ram0 = ram_percent()
    peak = ram0 or 0.0
    reason = None
    start = time.perf_counter()
    print('\n>>> %s\n    %s\n' % (label, cmdline), flush=True)
    with open(console, 'w', encoding='utf-8') as logf:
        logf.write('$ %s\n' % cmdline)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding='utf-8', errors='replace', bufsize=1)

        def pump():
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                try:
                    sys.stdout.write(line)
                except UnicodeEncodeError:  # never let console encoding block the child
                    sys.stdout.write(line.encode('ascii', 'replace').decode('ascii'))

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        try:
            while proc.poll() is None:
                time.sleep(2)
                ram = ram_percent()
                if ram is not None:
                    peak = max(peak, ram)
                elapsed = time.perf_counter() - start
                if ram is not None and ram > RAM_LIMIT_PERCENT:
                    reason = 'system RAM reached %.1f%% (> %.0f%%)' % (ram, RAM_LIMIT_PERCENT)
                elif elapsed > limit_s:
                    reason = 'run took longer than %.1f min' % (limit_s / 60)
                if reason:
                    proc.kill()
                    proc.wait()
                    break
        except KeyboardInterrupt:
            proc.kill()
            proc.wait()
            reason = 'interrupted by user (Ctrl+C)'
        reader.join(timeout=10)
    elapsed = time.perf_counter() - start
    add_machine_time(elapsed)
    record = dict(label=label, command=cmdline, returncode=proc.returncode, elapsed_s=round(elapsed, 3),
                  ram_percent_start=None if ram0 is None else round(ram0, 1),
                  ram_percent_peak=round(peak, 1), killed_reason=reason, console=rel(console))
    log_event('subprocess', **record)
    return record


def find_run_dir(work_dir):
    from save_checkpoints import find_run_dir as _find
    return _find(work_dir)


def move_aside(path, tag):
    target = path.with_name('%s_%s_%s' % (path.name, tag, datetime.datetime.now().strftime('%Y%m%d-%H%M%S')))
    path.rename(target)
    log_event('moved_aside', source=rel(path), target=rel(target), reason=tag)
    print('Moved %s -> %s' % (rel(path), rel(target)))
    return target


def run_with_retry(cmd_for, work_dir, label, limit_s):
    """One automatic retry after a crash; a second crash (or a watchdog kill) is a STOP."""
    for attempt in (1, 2):
        if work_dir.exists():
            move_aside(work_dir, 'failed' if attempt == 2 else 'previous')
        record = run_watched(cmd_for(), work_dir, '%s (attempt %d)' % (label, attempt), limit_s)
        if record['killed_reason']:
            log_event('stop', label=label, reason=record['killed_reason'])
            raise Stop('%s was stopped: %s. See %s.' % (label, record['killed_reason'], record['console']))
        run = find_run_dir(work_dir)
        ok = (record['returncode'] == 0 and run is not None
              and (run / 'execution_summary.json').is_file())
        if ok:
            return record, run
        log_event('crash', label=label, attempt=attempt, returncode=record['returncode'],
                  console=record['console'])
        print('\n!!! %s crashed (attempt %d, exit code %s). Log: %s'
              % (label, attempt, record['returncode'], record['console']), flush=True)
        if attempt == 1:
            log_event('retry', label=label)
            print('    Retrying once, as the todo allows.\n', flush=True)
    raise Stop('%s crashed twice. See the console.log files in %s.' % (label, rel(work_dir.parent)))


def remaining_limit(per_run_limit):
    used = load_state().get('machine_seconds', 0.0)
    return max(60.0, min(per_run_limit, PLAN_LIMIT_S - used))


# --------------------------------------------------------------------------- reading outputs

def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def finite_loss_check(train_rows, require_curl):
    keys = ['critic_loss', 'actor_loss', 'alpha_loss'] + (['curl_loss'] if require_curl else [])
    out = {}
    for key in keys + ['curl_loss']:
        values = [row[key] for row in train_rows if key in row]
        out[key] = dict(count=len(values), finite=all(math.isfinite(v) for v in values))
    missing = [k for k in keys if out[k]['count'] == 0]
    all_finite = all(v['finite'] for v in out.values())
    return out, missing, all_finite


def read_timing(path):
    with open(path, newline='', encoding='utf-8') as f:
        return [(int(r['decision']), float(r['wall_time_s']), r['phase']) for r in csv.DictReader(f)]


def timing_metrics(rows, init_steps, final_decision, num_eval_episodes, with_eval):
    start, end = init_steps + WINDOW[0], init_steps + WINDOW[1]
    t_start = next((t for d, t, p in rows if d == start and p == 'train'), None)
    t_end = next((t for d, t, p in rows if d == end and p in ('train', 'train_end')), None)
    if t_start is None or t_end is None:
        raise Stop('timing.csv has no rows at decisions %d and %d.' % (start, end))
    if any(p == 'eval_start' and start <= d < end for d, t, p in rows):
        raise Stop('An evaluation ran inside the timing window; periodic evaluation was not off.')
    train_rows = [(d, t) for d, t, p in rows if p in ('train', 'train_end') and start <= d <= end]
    intervals = [(t2 - t1) / (d2 - d1) for (d1, t1), (d2, t2) in zip(train_rows, train_rows[1:])]
    w0 = next((t for d, t, p in rows if d == 0 and p == 'warmup'), None)
    w1 = next((t for d, t, p in rows if d == init_steps and p == 'train'), None)
    result = dict(
        window_decisions=[start, end],
        t_dec_s_per_decision=(t_end - t_start) / (end - start),
        t_dec_100_decision_intervals=dict(n=len(intervals), min=min(intervals), max=max(intervals)),
        # raw extra, not in SUMMARY.md: random-action warm-up decisions (no updates)
        warmup_s_per_decision=None if w0 is None or w1 is None else (w1 - w0) / init_steps,
    )
    if with_eval:
        es = next((t for d, t, p in rows if d == final_decision and p == 'eval_start'), None)
        ee = next((t for d, t, p in rows if d == final_decision and p == 'eval_end'), None)
        if es is None or ee is None:
            raise Stop('timing.csv has no final evaluation rows.')
        result.update(eval_time_s=ee - es, num_eval_episodes=num_eval_episodes,
                      t_ep_s_per_episode=(ee - es) / num_eval_episodes)
    return result


# --------------------------------------------------------------------------- step 1: inspect

def cmd_inspect(a):
    preflight()
    OUT.mkdir(exist_ok=True)
    cuda = write_env_info(OUT / 'env_info.txt')
    print('Wrote %s' % rel(OUT / 'env_info.txt'))
    if not cuda:
        raise Stop('CUDA is not available to PyTorch.')
    cfg = effective_config()
    write_json(OUT / 'config.json', cfg)
    print('\nTraining loop: train.py main() | agent update: curl_sac.py CurlSacAgent.update() '
          '| evaluation: train.py evaluate()')
    print('\nEffective configuration (train.py defaults + %s):' % rel(LAUNCHER))
    header = ('task', 'repeat', 'dec/eval ep', 'batch', 'capacity', 'stack', 'img', 'eval eps', 'warm-up')
    print('  %-9s %6s %11s %6s %9s %6s %8s %8s %8s' % header)
    for task, t in cfg['tasks'].items():
        print('  %-9s %6d %11d %6d %9d %6d %4d->%-3d %8d %8d' % (
            task, t['action_repeat'], t['decisions_per_eval_episode'], t['batch_size'],
            t['replay_buffer_capacity'], t['frame_stack'], t['pre_transform_image_size'],
            t['image_size'], t['num_eval_episodes'], t['init_steps']))
    lc = cfg['launcher']
    print('  launcher flags: save_tb=%s save_model=%s save_video=%s device=%s eval_freq=%d' % (
        lc['save_tb'], lc['save_model'], lc['save_video'], lc['device'], lc['eval_freq']))
    problems = compare_config(cfg)
    log_event('result', step='inspect', config_problems=problems)
    if problems:
        raise Stop('Configuration differs from the todo table:\n  ' + '\n  '.join(problems))
    print('\nConfiguration matches the todo table. Warm-up = %d decisions.'
          % cfg['tasks']['cartpole']['init_steps'])


def need_config():
    cfg = read_json(OUT / 'config.json')
    if cfg is None:
        raise Stop('Run `python proposal_test.py inspect` first.')
    current = launcher_config()
    if {k: v for k, v in current.items() if k != 'launcher_line'} != \
            {k: v for k, v in cfg['launcher'].items() if k != 'launcher_line'}:
        raise Stop('scripts/train.ps1 changed since inspect. Run inspect again.')
    return cfg


# --------------------------------------------------------------------------- steps 3-4: verify

def cmd_verify(a):
    import torch
    preflight()
    cfg = need_config()
    vdir = OUT / 'verify'
    final = cfg['tasks']['cartpole']['init_steps'] + VERIFY_DECISIONS
    runs = {}
    # Evaluate once at step 0 (huge eval_freq) so the initial weights are saved too;
    # one evaluation episode keeps the check short. Evaluation is not timed here.
    for name, agent in (('flag_on', 'ablation'), ('flag_off', 'curl')):
        work = vdir / name
        cmd_for = lambda work=work, agent=agent: train_command(
            'cartpole', agent, VERIFY_DECISIONS, work, cfg,
            eval_overrides=dict(eval_freq=10 ** 9, num_eval_episodes=1))
        _, runs[name] = run_with_retry(cmd_for, work, 'verify cartpole %s' % name,
                                       remaining_limit(PILOT_LIMIT_S))

    def load(run, kind, step):
        return torch.load(run / 'model' / ('%s_%d.pt' % (kind, step)), map_location='cpu', weights_only=True)

    checks, details = {}, {}
    for name, run in runs.items():
        curl0, curlN = load(run, 'curl', 0), load(run, 'curl', final)
        crit0, critN = load(run, 'critic', 0), load(run, 'critic', final)
        w_diff = (curlN['W'] - curl0['W']).abs().max().item()
        enc_keys = [k for k in crit0 if k.startswith('encoder.')]
        enc_diff = max((critN[k].float() - crit0[k].float()).abs().max().item() for k in enc_keys)
        rows = read_jsonl(run / 'train.log')
        losses, missing, finite = finite_loss_check(rows, require_curl=(name == 'flag_off'))
        weights_finite = all(torch.isfinite(v).all().item() for sd in (curlN, critN) for v in sd.values()
                             if v.is_floating_point())
        summary = read_json(run / 'execution_summary.json')
        details[name] = dict(run_dir=rel(run), W_max_abs_change=w_diff, encoder_max_abs_change=enc_diff,
                             losses=losses, missing_losses=missing,
                             gradient_updates=summary['gradient_updates'])
        checks['%s: losses finite and logged' % name] = finite and not missing and weights_finite
        checks['%s: %d gradient updates' % (name, VERIFY_DECISIONS)] = \
            summary['gradient_updates'] == VERIFY_DECISIONS
    checks['flag on: W unchanged'] = details['flag_on']['W_max_abs_change'] == 0.0
    checks['flag off: W changes'] = details['flag_off']['W_max_abs_change'] > 0.0
    checks['flag on: encoder weights change'] = details['flag_on']['encoder_max_abs_change'] > 0.0
    checks['flag on: no contrastive loss logged'] = details['flag_on']['losses']['curl_loss']['count'] == 0
    checks['flag off: contrastive loss logged'] = details['flag_off']['losses']['curl_loss']['count'] > 0
    passed = all(checks.values())
    write_json(OUT / 'verification.json', dict(recorded=now(), git=git_info(), decisions=final,
                                               passed=passed, checks=checks, details=details))
    log_event('result', step='verify', passed=passed, checks=checks)
    print('\nVerification (todo step 4):')
    for k, v in checks.items():
        print('  [%s] %s' % ('PASS' if v else 'FAIL', k))
    if not passed:
        raise Stop('A verification check failed. See %s.' % rel(OUT / 'verification.json'))
    print('All checks passed.')


# --------------------------------------------------------------------------- steps 5-7: pilots

def pilot_dir(task, agent):
    return OUT / 'pilots' / ('%s_%s' % (task, agent))


def cmd_pilot(a):
    preflight()
    cfg = need_config()
    ver = read_json(OUT / 'verification.json')
    if not ver or not ver.get('passed'):
        raise Stop('The flag verification has not passed yet. Run `python proposal_test.py verify` first.')
    task, agent = a.task, a.agent
    work = pilot_dir(task, agent)
    result_path = work / 'pilot_result.json'
    if result_path.is_file():
        if not a.redo:
            print('%s_%s is already done (%s). Use --redo to run it again; the old one is kept.'
                  % (task, agent, rel(result_path)))
            return
        move_aside(work, 'old')
    t = cfg['tasks'][task]
    final = t['init_steps'] + PILOT_DECISIONS
    with_eval = agent == 'curl'   # todo 7: evaluation time only after CURL pilots
    extra = ['--timing_log', '--no_periodic_eval'] + ([] if with_eval else ['--no_final_eval'])
    record, run = run_with_retry(lambda: train_command(task, agent, PILOT_DECISIONS, work, cfg, extra=extra),
                                 work, 'pilot %s %s' % (task, agent), remaining_limit(PILOT_LIMIT_S))

    # Checks on the finished pilot.
    summary = read_json(run / 'execution_summary.json')
    rows = read_jsonl(run / 'train.log')
    losses, missing, finite = finite_loss_check(rows, require_curl=(agent == 'curl'))
    problems = []
    if summary['gradient_updates'] != PILOT_DECISIONS:
        problems.append('gradient_updates is %s, expected %d' % (summary['gradient_updates'], PILOT_DECISIONS))
    if missing or not finite:
        problems.append('losses missing %s or not finite: %s' % (missing, losses))
    if agent == 'ablation' and losses['curl_loss']['count']:
        problems.append('ablation pilot logged a contrastive loss')
    if problems:
        log_event('result', step='pilot', task=task, agent=agent, problems=problems)
        raise Stop('Pilot %s %s finished but a check failed: %s' % (task, agent, '; '.join(problems)))

    metrics = timing_metrics(read_timing(run / 'timing.csv'), t['init_steps'], final,
                             t['num_eval_episodes'], with_eval)
    result = dict(task=task, agent=agent, recorded=now(), git=git_info(), run_dir=rel(run),
                  command=record['command'], elapsed_s=record['elapsed_s'],
                  ram_percent_peak=record['ram_percent_peak'], init_steps=t['init_steps'],
                  decisions=final, eval_video=cfg['launcher']['save_video'], losses=losses, **metrics)
    write_json(result_path, result)
    log_event('result', step='pilot', task=task, agent=agent,
              t_dec=metrics['t_dec_s_per_decision'], t_ep=metrics.get('t_ep_s_per_episode'))
    print('\nPilot %s %s finished in %.1f min (peak RAM %.1f%%).' % (
        task, agent, record['elapsed_s'] / 60, record['ram_percent_peak']))
    print('  t_dec = %.5f s/decision over decisions [%d, %d)' % (
        metrics['t_dec_s_per_decision'], *metrics['window_decisions']))
    if with_eval:
        print('  t_ep  = %.3f s/episode (%d-episode evaluation took %.1f s, video %s)' % (
            metrics['t_ep_s_per_episode'], t['num_eval_episodes'], metrics['eval_time_s'],
            'on' if cfg['launcher']['save_video'] else 'off'))
    print('  Saved %s' % rel(result_path))


# --------------------------------------------------------------------------- step 7b: corruption

def make_corrupt_wrapper():
    import gym
    import numpy as np

    class CorruptFrames(gym.Wrapper):
        """Corrupt each new rendered frame once, before it enters the frame stack (Section 5b)."""

        def __init__(self, env, crop_offset, crop_size):
            super().__init__(env)
            self._max_episode_steps = env._max_episode_steps
            self.crop_offset, self.crop_size = crop_offset, crop_size
            self.condition, self.rng = None, None
            self.seconds, self.frames, self.top, self.left = 0.0, 0, 0, 0

        def configure(self, condition, rng):
            self.condition, self.rng = condition, rng
            self.seconds, self.frames = 0.0, 0

        def _apply(self, obs):
            family, level = self.condition
            x = obs.astype(np.float32) / 255.0
            if family == 'noise':        # fresh noise for every frame
                x += self.rng.normal(0.0, level, size=x.shape).astype(np.float32)
            elif family == 'brightness':  # fixed for the episode
                x += level
            elif family == 'contrast':    # around the fixed midpoint 0.5
                x = 0.5 + level * (x - 0.5)
            elif family == 'occlusion':   # black square, position fixed per episode, all channels
                x[:, self.top:self.top + level, self.left:self.left + level] = 0.0
            np.clip(x, 0.0, 1.0, out=x)
            return np.rint(x * 255.0).astype(np.uint8)

        def reset(self, **kwargs):
            obs = self.env.reset(**kwargs)
            start = time.perf_counter()
            if self.condition[0] == 'occlusion':  # inside the 84x84 centre-cropped view
                size = self.condition[1]
                self.top = self.crop_offset + int(self.rng.integers(0, self.crop_size - size + 1))
                self.left = self.crop_offset + int(self.rng.integers(0, self.crop_size - size + 1))
            obs = self._apply(obs)
            self.seconds += time.perf_counter() - start
            self.frames += 1
            return obs

        def step(self, action):
            obs, reward, done, info = self.env.step(action)
            start = time.perf_counter()
            obs = self._apply(obs)
            self.seconds += time.perf_counter() - start
            self.frames += 1
            return obs, reward, done, info

    return CorruptFrames


def cmd_corruption(a):
    import dmc2gym
    import numpy as np
    import torch
    import utils
    from save_checkpoints import build_agent, final_step
    preflight()
    cfg = need_config()
    missing = [task for task in EXPECTED_TASKS if not (pilot_dir(task, 'curl') / 'pilot_result.json').is_file()]
    if missing:
        raise Stop('CURL pilots missing for %s. Run them first.' % ', '.join(missing))
    CorruptFrames = make_corrupt_wrapper()
    device = torch.device('cuda')
    torch.zeros(1, device=device)
    torch.cuda.synchronize()  # CUDA start-up is not part of t_load
    started = time.perf_counter()
    rows, loads = [], {}
    cdir = OUT / 'corruption'
    cdir.mkdir(parents=True, exist_ok=True)
    try:
        for task in EXPECTED_TASKS:
            t = cfg['tasks'][task]
            run = find_run_dir(pilot_dir(task, 'curl'))
            model_dir = run / 'model'
            step = final_step(model_dir)

            # t_load: rebuild the agent and load the saved final actor and critic.
            t0 = time.perf_counter()
            actor_state = torch.load(model_dir / ('actor_%d.pt' % step), map_location=device, weights_only=True)
            critic_state = torch.load(model_dir / ('critic_%d.pt' % step), map_location=device, weights_only=True)
            agent, args = build_agent(run / 'args.json', actor_state, device)
            agent.actor.load_state_dict(actor_state)
            agent.critic.load_state_dict(critic_state)
            torch.cuda.synchronize()
            loads[task] = dict(t_load_s=time.perf_counter() - t0, checkpoint=rel(model_dir / ('actor_%d.pt' % step)))
            print('\n%s: t_load = %.3f s' % (task, loads[task]['t_load_s']))

            # Same evaluation environment as train.py (seed + 10000), with corruption added.
            env = dmc2gym.make(domain_name=task, task_name=t['task_name'], seed=PILOT_SEED + 10000,
                               visualize_reward=False, from_pixels=True,
                               height=t['pre_transform_image_size'], width=t['pre_transform_image_size'],
                               frame_skip=t['action_repeat'])
            offset = (t['pre_transform_image_size'] - t['image_size']) // 2
            corrupt = CorruptFrames(env, offset, t['image_size'])
            stacked = utils.FrameStack(corrupt, k=t['frame_stack'])
            for index, condition in enumerate(CORRUPTIONS):
                ram = ram_percent()
                if ram is not None and ram > RAM_LIMIT_PERCENT:
                    raise Stop('System RAM reached %.1f%% during the corruption timing.' % ram)
                if time.perf_counter() - started > remaining_limit(PILOT_LIMIT_S):
                    raise Stop('Corruption timing took longer than its time limit.')
                corrupt.configure(condition, np.random.default_rng([PILOT_SEED, index]))
                e0 = time.perf_counter()
                obs, done, decisions = stacked.reset(), False, 0
                while not done:  # one full evaluation episode, as in evaluate()
                    obs = utils.center_crop_image(obs, t['image_size'])
                    with utils.eval_mode(agent):
                        action = agent.select_action(obs)
                    obs, _, done, _ = stacked.step(action)
                    decisions += 1
                episode_s = time.perf_counter() - e0
                rows.append(dict(task=task, family=condition[0], level=condition[1],
                                 condition='%s %s' % condition, decisions=decisions,
                                 frames_corrupted=corrupt.frames, corruption_s=corrupt.seconds,
                                 t_corr_s_per_decision=corrupt.seconds / decisions,
                                 episode_wall_s=episode_s))
                print('  %-17s %4d decisions  t_corr = %.6f s/decision' % (
                    '%s %s' % condition, decisions, corrupt.seconds / decisions))
            stacked.close()
            del agent
            torch.cuda.empty_cache()
    finally:
        add_machine_time(time.perf_counter() - started)
    with open(cdir / 'corruption_timing.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(cdir / 'corruption_result.json', dict(
        recorded=now(), git=git_info(), seed=PILOT_SEED, eval_env_seed=PILOT_SEED + 10000,
        note='Timing only. Episode returns are not recorded.', t_load=loads,
        t_corr=[{k: r[k] for k in ('task', 'condition', 't_corr_s_per_decision', 'decisions')} for r in rows]))
    log_event('result', step='corruption', t_load={k: v['t_load_s'] for k, v in loads.items()})
    print('\nSaved %s and %s' % (rel(cdir / 'corruption_timing.csv'), rel(cdir / 'corruption_result.json')))


# --------------------------------------------------------------------------- steps 6, 8: summary

def cmd_summary(a):
    cfg = read_json(OUT / 'config.json')
    ver = read_json(OUT / 'verification.json')
    corr = read_json(OUT / 'corruption' / 'corruption_result.json')
    pilots = {(task, agent): read_json(pilot_dir(task, agent) / 'pilot_result.json')
              for task in EXPECTED_TASKS for agent in AGENTS}
    missing = [n for n, ok in [('inspect', cfg), ('verify', ver), ('corruption', corr)] if not ok]
    missing += ['pilot %s %s' % k for k, v in pilots.items() if not v]
    na = 'not measured'
    L = ['# CURL timing pilots: summary', '',
         'Generated %s on branch `%s`, commit `%s`.' % (now(), *git_info().values()),
         'Measured per-unit costs only; no totals. Environment: `pilot_timing/env_info.txt`.', '']
    if missing:
        L += ['**Incomplete:** not yet run: %s.' % ', '.join(missing), '']

    L += ['## Effective configuration', '']
    if cfg:
        L += ['| task | action repeat | decisions per eval episode | batch | replay capacity | '
              'frame stack | image | eval episodes | warm-up (decisions) |',
              '|---|---|---|---|---|---|---|---|---|']
        for task, t in cfg['tasks'].items():
            L.append('| %s %s | %d | %d | %d | %d | %d | %d -> %d | %d | %d |' % (
                task, t['task_name'], t['action_repeat'], t['decisions_per_eval_episode'], t['batch_size'],
                t['replay_buffer_capacity'], t['frame_stack'], t['pre_transform_image_size'],
                t['image_size'], t['num_eval_episodes'], t['init_steps']))
        lc = cfg['launcher']
        w = cfg['tasks']['cartpole']['init_steps']
        L += ['', '- Pilots: seed %d, warm-up + %d decisions, periodic evaluation off, '
                  '`t_dec` window [%d, %d) decisions.' % (PILOT_SEED, PILOT_DECISIONS, w + WINDOW[0], w + WINDOW[1]),
              '- Launcher flags kept: `--save_tb` %s, `--save_model` %s, `--save_video` %s, device %s.' % (
                  lc['save_tb'], lc['save_model'], lc['save_video'], lc['device'])]
    else:
        L.append(na)

    L += ['', '## Per-unit costs', '',
          '| task | agent | t_dec (s/decision) | t_ep (s/episode, CURL only) | eval video on/off |',
          '|---|---|---|---|---|']
    for (task, agent), p in pilots.items():
        if p:
            t_ep = '%.3f' % p['t_ep_s_per_episode'] if 't_ep_s_per_episode' in p else '-'
            video = ('on' if p['eval_video'] else 'off') if agent == 'curl' else '-'
            L.append('| %s | %s | %.5f | %s | %s |' % (task, agent, p['t_dec_s_per_decision'], t_ep, video))
        else:
            L.append('| %s | %s | %s | %s | %s |' % (task, agent, na, na if agent == 'curl' else '-', '-'))

    L += ['', '## Corruption evaluation overhead (step 7b)', '']
    if corr:
        L += ['| task | corruption condition | t_corr (extra s/decision) |', '|---|---|---|']
        for r in corr['t_corr']:
            L.append('| %s | %s | %.6f |' % (r['task'], r['condition'], r['t_corr_s_per_decision']))
        L += ['', '| task | t_load (s) |', '|---|---|']
        for task, v in corr['t_load'].items():
            L.append('| %s | %.3f |' % (task, v['t_load_s']))
    else:
        L.append(na)

    L += ['', '## Verification (step 4)', '']
    if ver:
        L.append('Cartpole, warm-up + %d decisions, flag on and off. Overall: **%s**.' % (
            VERIFY_DECISIONS, 'PASS' if ver['passed'] else 'FAIL'))
        L.append('')
        for k, v in ver['checks'].items():
            L.append('- %s: %s' % (k, 'PASS' if v else 'FAIL'))
        d = ver['details']
        L.append('- Max |change| of W: flag on %g, flag off %g. Max |change| of encoder weights: '
                 'flag on %g, flag off %g.' % (d['flag_on']['W_max_abs_change'], d['flag_off']['W_max_abs_change'],
                                               d['flag_on']['encoder_max_abs_change'],
                                               d['flag_off']['encoder_max_abs_change']))
    else:
        L.append(na)

    L += ['', '## Code changes', '']
    commits = git('log', '--reverse', '--format=- `%h` %s', 'master..HEAD')
    L.append(commits or '- (no commits on this branch)')
    dirty = git('status', '--porcelain', '--', *CODE_FILES)
    if dirty:
        L.append('- Uncommitted code changes at summary time: `%s`' % dirty.replace('\n', '; '))

    log = read_log()
    L += ['', '## Commands run', '']
    for e in log:
        if e['event'] == 'invocation':
            L.append('- %s `%s`' % (e['time'], e['argv']))
        elif e['event'] == 'subprocess':
            L.append('  - %s (exit %s, %.1f s): `%s`' % (e['label'], e['returncode'], e['elapsed_s'], e['command']))

    L += ['', '## Errors and retries', '']
    problems = [e for e in log if e['event'] in ('crash', 'retry', 'stop', 'error', 'moved_aside')]
    for e in problems:
        detail = {k: v for k, v in e.items() if k not in ('time', 'event')}
        L.append('- %s **%s** %s' % (e['time'], e['event'], json.dumps(detail)))
    if not problems:
        L.append('None.')
    L.append('')
    (OUT / 'SUMMARY.md').write_text('\n'.join(L), encoding='utf-8')
    print('Wrote %s' % rel(OUT / 'SUMMARY.md'))
    if missing:
        print('Incomplete: %s' % ', '.join(missing))

    # Last: export the pilot checkpoints for later rendered demos.
    print('\nExporting pilot checkpoints (save_checkpoints.py export)...')
    cmd = [sys.executable, 'save_checkpoints.py', 'export']
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, MUJOCO_GL='glfw'))
    log_event('subprocess', label='export checkpoints', command=subprocess.list2cmdline(cmd),
              returncode=res.returncode, elapsed_s=round(time.perf_counter() - t0, 3),
              killed_reason=None, console=None)
    if res.returncode:
        print('Checkpoint export reported a problem (exit %d); the summary is still valid.' % res.returncode)


# --------------------------------------------------------------------------- status

def cmd_status(a):
    print('Branch: %s | machine time used: %.1f / %d min' % (
        git_info()['branch'], load_state().get('machine_seconds', 0.0) / 60, PLAN_LIMIT_S // 60))
    steps = [('inspect', OUT / 'config.json', 'python proposal_test.py inspect'),
             ('verify', OUT / 'verification.json', 'python proposal_test.py verify')]
    for agent in AGENTS:
        for task in EXPECTED_TASKS:
            steps.append(('pilot %s %s' % (task, agent), pilot_dir(task, agent) / 'pilot_result.json',
                          'python proposal_test.py pilot --task %s --agent %s' % (task, agent)))
    steps += [('corruption', OUT / 'corruption' / 'corruption_result.json', 'python proposal_test.py corruption'),
              ('summary', OUT / 'SUMMARY.md', 'python proposal_test.py summary')]
    next_cmd = None
    for name, path, command in steps:
        done = path.is_file()
        if name == 'verify' and done:
            done = bool(read_json(path).get('passed'))
        print('  [%s] %s' % ('x' if done else ' ', name))
        if not done and next_cmd is None:
            next_cmd = command
    print('Next: %s' % (next_cmd or 'all done'))


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('inspect', help='todo 1: environment info and configuration check')
    sub.add_parser('verify', help='todo 3-4: verify --disable_contrastive on Cartpole')
    p = sub.add_parser('pilot', help='todo 5-7: one timed pilot')
    p.add_argument('--task', choices=list(EXPECTED_TASKS), required=True)
    p.add_argument('--agent', choices=AGENTS, required=True)
    p.add_argument('--redo', action='store_true', help='run again; the previous pilot is moved aside, not deleted')
    sub.add_parser('corruption', help='todo 7b: corruption overhead and checkpoint load time')
    sub.add_parser('summary', help='todo 6, 8: write SUMMARY.md, then export checkpoints')
    sub.add_parser('status', help='show progress and the next command')
    a = parser.parse_args()

    if a.cmd == 'status':
        cmd_status(a)
        return 0
    OUT.mkdir(exist_ok=True)
    log_event('invocation', argv=subprocess.list2cmdline(['python', 'proposal_test.py'] + sys.argv[1:]),
              **git_info())
    start = time.perf_counter()
    handlers = dict(inspect=cmd_inspect, verify=cmd_verify, pilot=cmd_pilot,
                    corruption=cmd_corruption, summary=cmd_summary)
    try:
        handlers[a.cmd](a)
        return 0
    except Stop as e:
        log_event('stop', step=a.cmd, reason=str(e))
        print('\nSTOP AND ASK: %s' % e, file=sys.stderr)
        return 2
    except Exception as e:
        log_event('error', step=a.cmd, error=repr(e), traceback=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        # verify/pilot count child-process time in run_watched, corruption counts its own;
        # inspect is counted here.
        if a.cmd == 'inspect':
            add_machine_time(time.perf_counter() - start)


if __name__ == '__main__':
    sys.exit(main())
