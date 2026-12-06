"""Split the study into N parts, one per pod, and run one part.

    python run_part.py --list                  # which experiments each of the 5 parts runs; starts nothing
    python run_part.py 3                       # run part 3 of 5 on this pod
    python run_part.py 3 --parts 6             # part 3 of 6 (every pod must use the same --parts)
    python run_part.py 3 --phase milestone     # only part 3's share of the milestone experiments
    python run_part.py 3 --dry_run             # list part 3's experiments and train.py commands
    python run_part.py --status                # progress of every experiment on this machine, by part
    python run_part.py --status --synced sync  # the same for the pods' folders synced to this computer
    python run_part.py 1 --smoke --max_jobs 2  # short test runs (seed + 100) to check a new pod
    python run_part.py --merge_status sync     # on your computer: put every pod's block into STUDY_STATUS.md

The 30 experiments form two phases:
  milestone  CURL on all three tasks (15 runs) and the Cartpole ablation (5 runs)
  rest       the Finger and Walker ablation (10 runs)
Each part runs its share of the milestone phase first, then its share of the rest, so every pod
finishes the milestone work before it starts on the rest. Inside a part the CURL runs go first
(proposal v2: "the 15 CURL runs go first"), Cartpole, Finger, Walker, then the ablation runs.
Within a phase the experiments are shared out by estimated hours: longest first, each to the part
with the least work so far (for the rest phase, counting the part's milestone hours), so all parts
end at about the same time. With 5 parts, part k runs seed k of every experiment.

Each experiment is run_experiment.run(): train, check, prune checkpoints, robustness sweep. Starting a
part again is safe: finished experiments are skipped and an interrupted one is trained again. A lock
file stops the same part from running twice at once; a lock left by a crash is taken over.

STUDY_STATUS.md (repository root) holds the plan and one block per pod. A running part rewrites only
its own block, at every experiment start and end and every 10 minutes, and writes a copy of the block
to runs/status/, which syncs to your computer. The pods' copies of the file can be merged with
--merge_status (or with git: the blocks never touch).
"""
import argparse
import datetime
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import run_experiment as rx

# Hours per experiment, DERIVED from the pilot timings (proposal v2 Table 1, pilot handoff section 9.3):
# training with its 51 evaluations, plus the 15-condition sweep. Used only to balance the parts.
TRAIN_HOURS = {('cartpole', 'curl'): 1.43, ('cartpole', 'ablation'): 1.12,
               ('finger', 'curl'): 5.63, ('finger', 'ablation'): 4.42,
               ('walker', 'curl'): 5.66, ('walker', 'ablation'): 4.45}
SWEEP_HOURS = {'cartpole': 0.04, 'finger': 0.13, 'walker': 0.14}
TASK_ORDER = list(rx.TASKS)     # cartpole, finger, walker
AGENT_ORDER = list(rx.AGENTS)   # curl, ablation
PHASES = {
    'milestone': [(t, 'curl', s) for t in TASK_ORDER for s in rx.SEEDS]
                 + [('cartpole', 'ablation', s) for s in rx.SEEDS],
    'rest': [(t, 'ablation', s) for t in ('finger', 'walker') for s in rx.SEEDS],
}
SMOKE_SEED_OFFSET = 100         # smoke runs use seeds 101-105; seeds 1-5 are reserved for the study
STATUS_FILE = 'STUDY_STATUS.md'  # repository root for the study; runs/smoke/ for smoke tests
STATUS_EVERY = 600              # seconds between status updates while an experiment runs
BEGIN = '<!-- BEGIN part %d of %d: written only by pod %d -->'
END = '<!-- END part %d of %d -->'
BLOCK_RE = re.compile(r'<!-- BEGIN part (\d+) of (\d+)[^>]*-->.*?<!-- END part \1 of \2 -->', re.S)


def est_hours(job):
    task, agent, _ = job
    return TRAIN_HOURS[task, agent] + SWEEP_HOURS[task]


def run_order(job):
    """Inside a part: CURL before the ablation (proposal v2), then Cartpole, Finger, Walker."""
    task, agent, seed = job
    return AGENT_ORDER.index(agent), TASK_ORDER.index(task), seed


def split(jobs, load):
    """Share jobs out over len(load) parts: longest first, each to the part with the least work so far
    (ties: lowest part). load holds each part's hours from earlier phases and is updated in place."""
    parts = [[] for _ in load]
    for job in sorted(jobs, key=lambda j: (-est_hours(j),) + run_order(j)):
        k = min(range(len(load)), key=lambda i: (round(load[i], 6), i))
        parts[k].append(job)
        load[k] += est_hours(job)
    return [sorted(p, key=run_order) for p in parts]


def plan(n, phase):
    """plan(n, phase)[k] = [(phase name, (task, agent, seed)), ...] in the order part k + 1 runs them.
    The rest phase is shared out on top of the milestone hours, so the parts end at similar times."""
    parts, load = [[] for _ in range(n)], [0.0] * n
    for name in ('milestone', 'rest'):
        shares = split(PHASES[name], load)
        if phase in ('all', name):
            for k, jobs in enumerate(shares):
                parts[k] += [(name, job) for job in jobs]
    return parts


def part_hours(jobs, phase=None):
    return sum(est_hours(job) for ph, job in jobs if phase in (None, ph))


def show_plan(n, phase, only=None):
    parts = plan(n, phase)
    total = sum(part_hours(p) for p in parts)
    print('Plan: %d experiments in %d parts (phase: %s). Hours are estimates derived from the pilot '
          'timings, used only to balance the parts.' % (sum(map(len, parts)), n, phase))
    for k, jobs in enumerate(parts, 1):
        if only and k != only:
            continue
        split_text = ', '.join('%s %.1f h' % (ph, part_hours(jobs, ph)) for ph in ('milestone', 'rest')
                               if part_hours(jobs, ph))
        print('\nPart %d: est. %.1f h (%s)' % (k, part_hours(jobs), split_text or 'nothing to do'))
        for i, (ph, (task, agent, seed)) in enumerate(jobs, 1):
            print('  %2d. %-9s  %-8s  %-8s  seed %d   %.1f h'
                  % (i, ph, task, agent, seed, est_hours((task, agent, seed))))
    longest = max(part_hours(p) for p in parts)
    print('\nAll parts: est. %.1f h of work; the longest part takes est. %.1f h (%.1f h with the 25%% margin).'
          % (total, longest, 1.25 * longest))


def status_paths(smoke):
    """(the status file, the folder for each pod's own copy of its block, which syncs to your computer)."""
    if smoke:
        return rx.SMOKE['root'] / STATUS_FILE, rx.SMOKE['root'] / 'status'
    return rx.ROOT / STATUS_FILE, rx.STUDY_ROOT.parent / 'status'


def status_head(n):
    """The fixed top of the status file: how it works and the whole plan, briefly."""
    parts = plan(n, 'all')
    milestone = max(part_hours(p, 'milestone') for p in parts)
    everything = max(part_hours(p) for p in parts)
    return '\n'.join([
        '# Study status: CURL reproduction and robustness extension',
        '',
        'Written by `run_part.py`; do not edit by hand. Each pod rewrites only its own block below (between '
        'its BEGIN and END lines): at every experiment start and end, and every %d minutes while one runs. '
        'A copy of each block also syncs to your computer (`sync/pod<k>/status/`). Combine them with '
        '`py run_part.py --merge_status sync`, or git-merge the pods\' copies of this file: the blocks never '
        'touch, so the merge has no conflicts.' % (STATUS_EVERY // 60),
        '',
        '**Plan (proposal v2).** 30 experiments: 3 DMControl tasks (cartpole swingup, finger spin, walker '
        'walk) × 2 agents (CURL; the matched ablation without the contrastive loss) × seeds 1–5. Each trains '
        'for 500k environment steps with 51 clean evaluations of 10 episodes, then runs the robustness sweep '
        '(clean + 14 corruptions, episode seeds 10001–10010) on its final checkpoint.',
        '',
        '- **Milestone phase** (progress presentation): CURL on all three tasks (the reproduction) and the '
        'Cartpole ablation (the first extension result, 5 paired seeds).',
        '- **Rest phase** (final report): the Finger and Walker ablation.',
        '- %d pods, one part each, CURL runs first. Longest part: est. %.1f h for the milestone phase, '
        '%.1f h for everything (estimates derived from the pilot timings).' % (n, milestone, everything),
    ])


def status_block(k, n, smoke=False, note=None, base=None):
    """Pod k's block: one line per experiment of part k. note=None: nothing has run yet (plan only)."""
    rows, complete, left = [], 0, 0.0
    for i, (ph, (task, agent, seed)) in enumerate(plan(n, 'all')[k - 1], 1):
        seed += SMOKE_SEED_OFFSET if smoke else 0
        if note is None:
            d = dict(state='not here', done=None, evals='-', last='-', sweep='-', hours='-')
        else:
            d = rx.describe(task, agent, seed, smoke, base)
        complete += d['state'] == 'complete'
        left += hours_left(task, agent, d)
        rows.append('| %d | %s | %s %s | %d | %s | %s | %s | %s | %s | %s |' % (
            i, ph, task, agent, seed, 'not started' if d['state'] == 'not here' else d['state'],
            '-' if d['done'] is None else '%d%%' % (100 * d['done']), d['evals'], d['last'], d['sweep'],
            d['hours']))
    if note is None:
        title, line = 'not started', 'No update from pod %d yet.' % k
    else:
        title = '%d of %d experiments complete, est. %.1f h left' % (complete, len(rows), left)
        line = 'Updated %s on %s. %s' % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                                         socket.gethostname(), note)
    return '\n'.join([BEGIN % (k, n, k), '### Pod %d (part %d of %d): %s' % (k, k, n, title), '', line, '',
                      '| # | phase | experiment | seed | state | done | evals | last eval | sweep | train h |',
                      '|---|---|---|---|---|---|---|---|---|---|'] + rows + [END % (k, n)])


def read_blocks(text, n):
    """{k: block} of the blocks in text that belong to an n-part plan."""
    return {int(m.group(1)): m.group(0) for m in BLOCK_RE.finditer(text) if int(m.group(2)) == n}


def render_status(n, blocks):
    return '\n\n'.join([status_head(n)] + [blocks.get(k) or status_block(k, n)
                                           for k in range(1, n + 1)]) + '\n'


def write_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8', newline='\n')
    os.replace(tmp, path)


_status_lock = threading.Lock()


def update_status(k, n, smoke, note):
    """Rewrite pod k's block in the status file, leaving every other block as it is, and write the block to
    the synced status folder. A failure is printed and ignored: the status must never stop the study."""
    try:
        with _status_lock:
            path, copies = status_paths(smoke)
            block = status_block(k, n, smoke, note=note)
            blocks = read_blocks(path.read_text(encoding='utf-8'), n) if path.is_file() else {}
            blocks[k] = block
            write_atomic(path, render_status(n, blocks))
            write_atomic(copies / ('part%d_of_%d.md' % (k, n)), block + '\n')
    except Exception as e:  # noqa: BLE001
        print('WARNING: could not update %s (%s); the study goes on.' % (STATUS_FILE, e), flush=True)


def merge_status(n, synced, smoke):
    """On your computer: copy each pod's own block (synced to <synced>/pod<k>/status/) into the status file."""
    path, _ = status_paths(smoke)
    blocks = read_blocks(path.read_text(encoding='utf-8'), n) if path.is_file() else {}
    for k in range(1, n + 1):
        copy = Path(synced) / ('pod%d' % k) / ('smoke/status' if smoke else 'status') / ('part%d_of_%d.md' % (k, n))
        block = read_blocks(copy.read_text(encoding='utf-8'), n).get(k) if copy.is_file() else None
        if block:
            blocks[k] = block
            print('pod %d: block taken from %s' % (k, copy))
        else:
            print('pod %d: nothing synced yet (%s); its block stays as it was' % (k, copy))
    write_atomic(path, render_status(n, blocks))
    print('Wrote %s' % path)


def process_alive(pid):
    """Is pid a live run_part.py process (Linux), or any live process (other systems)?"""
    if sys.platform.startswith('linux'):
        try:
            return b'run_part.py' in Path('/proc/%d/cmdline' % pid).read_bytes()
        except OSError:
            return False
    if os.name == 'nt':
        out = subprocess.run(['tasklist', '/FI', 'PID eq %d' % pid, '/FO', 'CSV', '/NH'],
                             stdout=subprocess.PIPE, text=True, errors='replace').stdout
        return '"%d"' % pid in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def take_lock(path):
    """One process per part. A lock left by a dead process (crash, pod restart) is taken over."""
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            old = {}
        pid = old.get('pid')
        if pid and pid != os.getpid() and old.get('host') == socket.gethostname() and process_alive(pid):
            print('STOP: this part is already running on this machine (pid %d, started %s). Watch it with '
                  '--status instead of starting it twice.' % (pid, old.get('started')))
            return False
        print('Taking over the lock of an earlier run of this part that is no longer running (started %s).'
              % old.get('started', '?'))
    path.write_text(json.dumps(dict(pid=os.getpid(), host=socket.gethostname(),
                                    started=datetime.datetime.now().isoformat(timespec='seconds'))),
                    encoding='utf-8')
    return True


def run_part(k, n, phase, smoke, max_jobs):
    jobs = plan(n, phase)[k - 1]
    if max_jobs:
        jobs = jobs[:max_jobs]
    if not jobs:
        print('Part %d of %d has no experiments in phase %s.' % (k, n, phase))
        return 0
    show_plan(n, phase, only=k)
    root = rx.SMOKE['root'] if smoke else rx.STUDY_ROOT
    log_path = root / 'parts' / ('part%d_of_%d.jsonl' % (k, n))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock = log_path.with_suffix('.lock')
    if not take_lock(lock):
        return rx.NEEDS_PERSON
    try:
        return run_jobs(k, n, phase, smoke, jobs, log_path)
    finally:
        lock.unlink(missing_ok=True)


def run_jobs(k, n, phase, smoke, jobs, log_path):
    """Run the part's experiments one after another (the caller holds the part's lock)."""

    def log(**event):
        event['time'] = datetime.datetime.now().isoformat(timespec='seconds')
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(event) + '\n')

    log(event='part_start', part=k, parts=n, phase=phase, smoke=smoke,
        jobs=[[ph, t, a, s] for ph, (t, a, s) in jobs])
    results, started = [], time.time()
    note = {'text': 'Started phase %s.' % phase}
    update_status(k, n, smoke, note['text'])
    stop = threading.Event()

    def heartbeat():  # keeps this pod's status block current while a long experiment runs
        while not stop.wait(STATUS_EVERY):
            update_status(k, n, smoke, note['text'])

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        for i, (ph, (task, agent, seed)) in enumerate(jobs, 1):
            if smoke:
                seed += SMOKE_SEED_OFFSET
            print('\n===== part %d of %d, experiment %d/%d: %s %s seed %d (%s phase, est. %.1f h)%s'
                  % (k, n, i, len(jobs), task, agent, seed, ph, est_hours((task, agent, seed)),
                     ' SMOKE' if smoke else ''), flush=True)
            log(event='start', phase=ph, task=task, agent=agent, seed=seed)
            note['text'] = 'Running experiment %d of %d in phase %s: %s %s seed %d.' % (
                i, len(jobs), phase, task, agent, seed)
            update_status(k, n, smoke, note['text'])
            t0 = time.time()
            try:
                # Holding the lock means no other process trains this part, so unfinished runs restart now.
                code = rx.run(task, agent, seed, smoke=smoke, restart_unfinished=True)
            except Exception:  # noqa: BLE001 - report it and go on with the next experiment
                traceback.print_exc()
                code = rx.FAILED
            hours = (time.time() - t0) / 3600
            log(event='end', phase=ph, task=task, agent=agent, seed=seed, code=code, hours=round(hours, 3))
            results.append((ph, task, agent, seed, code, hours))
    finally:
        stop.set()

    names = {rx.DONE: 'done', rx.FAILED: 'FAILED', rx.NEEDS_PERSON: 'NEEDS YOU'}
    print('\n===== part %d of %d finished in %.2f h. Log: %s' % (k, n, (time.time() - started) / 3600, log_path))
    for ph, task, agent, seed, code, hours in results:
        print('  %-9s  %-8s  %-8s  seed %-3d  %-9s  %.2f h' % (ph, task, agent, seed, names[code], hours))
    bad = [r for r in results if r[4] != rx.DONE]
    if bad:
        print('%d of %d experiments need attention: scroll up to their FAILED or STOP lines, fix the cause, '
              'then run this same command again (finished experiments are skipped).' % (len(bad), len(results)))
    log(event='part_end', failed=len(bad))
    update_status(k, n, smoke, 'Phase %s finished: %d of %d experiments done%s.' % (
        phase, len(results) - len(bad), len(results),
        ', %d need attention (see the part log)' % len(bad) if bad else ''))
    return 1 if bad else 0


def hours_left(task, agent, d):
    """Estimated hours until this experiment is complete, from its state (pilot estimates otherwise)."""
    if d['state'] == 'complete':
        return 0.0
    if d['state'] == 'trained':
        return SWEEP_HOURS[task]
    if d['state'] == 'running' and d['left'] is not None:
        return d['left'] + SWEEP_HOURS[task]
    return TRAIN_HOURS[task, agent] + SWEEP_HOURS[task]


def show_status(n, only, smoke, synced=None):
    """synced: the folder holding pod1 ... podN, the pods' runs/ folders synced to this computer."""
    print('%-4s  %-9s  %-8s  %-8s  %-4s  %-9s  %-5s  %-7s  %-6s  %-9s  %-7s  %s' % (
        'part', 'phase', 'task', 'agent', 'seed', 'state', 'done', 'left h', 'evals', 'last eval', 'sweep',
        'hours'))
    for k, jobs in enumerate(plan(n, 'all'), 1):
        if only and k != only:
            continue
        base = None
        if synced:
            base = Path(synced) / ('pod%d' % k) / ('smoke' if smoke else 'study')
        complete, left = 0, 0.0
        for ph, (task, agent, seed) in jobs:
            seed += SMOKE_SEED_OFFSET if smoke else 0
            d = rx.describe(task, agent, seed, smoke, base)
            complete += d['state'] == 'complete'
            h = hours_left(task, agent, d)
            left += h
            print('%-4d  %-9s  %-8s  %-8s  %-4d  %-9s  %-5s  %-7s  %-6s  %-9s  %-7s  %s%s' % (
                k, ph, task, agent, seed, d['state'], '-' if d['done'] is None else '%d%%' % (100 * d['done']),
                '%.1f' % h, d['evals'], d['last'], d['sweep'], d['hours'],
                '  ' + '; '.join(d['problems']) if d['state'] == 'PROBLEM' else ''))
        print('      part %d: %d of %d experiments complete, est. %.1f h left%s\n'
              % (k, complete, len(jobs), left, '  (%s)' % base if base else ''))
    print('States: complete = trained and swept; trained = sweep missing or partial; running = written in '
          'the last %d min; stopped = unfinished, will restart; not here = not found in this folder.\n'
          '"left h" uses the measured speed of a running run, otherwise the pilot estimates; smoke runs '
          'use the real-run estimates.' % (rx.IDLE_SECONDS // 60))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('part', nargs='?', type=int, help='which part to run, 1 ... --parts')
    p.add_argument('--parts', type=int, default=5, help='number of pods sharing the study (default 5)')
    p.add_argument('--phase', choices=('all', 'milestone', 'rest'), default='all',
                   help='all = milestone share first, then the rest (default)')
    p.add_argument('--list', action='store_true', help='print the plan of every part and exit')
    p.add_argument('--status', action='store_true', help='progress of the experiments found on this machine')
    p.add_argument('--synced', default=None, metavar='DIR',
                   help='with --status: read DIR/pod<k>/study (the pods synced here) instead of runs/study')
    p.add_argument('--dry_run', action='store_true', help='print this part\'s experiments and commands only')
    p.add_argument('--smoke', action='store_true', help='short test runs under runs/smoke, seeds + 100')
    p.add_argument('--max_jobs', type=int, default=None, help='run only the first N experiments of the part')
    p.add_argument('--merge_status', default=None, metavar='DIR',
                   help='on your computer: copy each pod\'s block from DIR/pod<k>/status/ into STUDY_STATUS.md')
    a = p.parse_args()
    if a.parts < 1:
        p.error('--parts must be at least 1')
    if a.part is not None and not 1 <= a.part <= a.parts:
        p.error('part must be between 1 and %d' % a.parts)

    if a.merge_status:
        merge_status(a.parts, a.merge_status, a.smoke)
        return 0
    if a.status:
        show_status(a.parts, a.part, a.smoke, a.synced)
        return 0
    if a.list or a.part is None:
        show_plan(a.parts, a.phase)
        if a.part is None and not a.list:
            print('\nGive a part number to run one part, e.g.:  python run_part.py 1')
        return 0
    if a.dry_run:
        show_plan(a.parts, a.phase, only=a.part)
        print('\ntrain.py commands of part %d (each is followed by the check, pruning and the sweep):' % a.part)
        for ph, (task, agent, seed) in plan(a.parts, a.phase)[a.part - 1][:a.max_jobs or None]:
            seed += SMOKE_SEED_OFFSET if a.smoke else 0
            print(' '.join(rx.command(task, agent, seed, a.smoke)))
        return 0
    return run_part(a.part, a.parts, a.phase, a.smoke, a.max_jobs)


if __name__ == '__main__':
    sys.exit(main())
