"""Paired robustness evaluation of one trained run (proposal v2, Section 5b).

For each condition (clean + 14 corruptions) and each episode seed 10001-10010, it creates
a fresh environment with that seed, corrupts every new frame once before the frame stack,
and runs the deterministic policy of the saved checkpoint. The corruption RNG is seeded with
(episode_seed, condition_index) only, so both agents and all training seeds get the same
initial states, noise draws and occlusion positions.

    python evaluate_robustness.py --run_dir runs/study/cartpole_curl/<exp_name>
    python evaluate_robustness.py --run_dir <run> --families noise       # clean + one family
    python evaluate_robustness.py --run_dir <run> --step 12500           # an earlier checkpoint

Writes <run_dir>/robustness.csv (final checkpoint) or robustness_step<N>.csv (with --step),
one row per episode, plus a .meta.json next to it. Rows already in the file are skipped,
so an interrupted evaluation can simply be started again.
"""
import argparse
import csv
import datetime
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl' if sys.platform.startswith('linux') else 'glfw')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import dmc2gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import utils  # noqa: E402
from corruptions import CONDITIONS, FAMILIES, CorruptFrames  # noqa: E402
from save_checkpoints import build_agent, final_step, sha256  # noqa: E402

EPISODE_SEEDS = tuple(range(10001, 10011))
FIELDS = ['task', 'agent', 'train_seed', 'checkpoint_step', 'env_steps', 'condition_index', 'family',
          'level', 'episode_seed', 'return', 'decisions', 'saturation', 'occlusion_top',
          'occlusion_left', 'wall_s']


def load_run(run_dir, step, device):
    """Rebuild the agent from args.json and load the actor and critic saved at `step` (default: last)."""
    model_dir = run_dir / 'model' if (run_dir / 'model').is_dir() else run_dir
    step = final_step(model_dir) if step is None else step
    if step is None:
        sys.exit('No actor_<step>.pt in %s' % model_dir)
    paths = [model_dir / ('actor_%d.pt' % step), model_dir / ('critic_%d.pt' % step)]
    actor_state, critic_state = (torch.load(p, map_location=device, weights_only=True) for p in paths)
    agent, args = build_agent(run_dir / 'args.json', actor_state, device)
    agent.actor.load_state_dict(actor_state)
    agent.critic.load_state_dict(critic_state)
    return agent, args, step, {p.name: sha256(p) for p in paths}


def run_episode(agent, args, condition_index, episode_seed):
    """One deterministic episode under one condition. Returns (return, decisions, saturation, box)."""
    family, level = CONDITIONS[condition_index]
    env = dmc2gym.make(domain_name=args.domain_name, task_name=args.task_name, seed=episode_seed,
                       visualize_reward=False, from_pixels=True,
                       height=args.pre_transform_image_size, width=args.pre_transform_image_size,
                       frame_skip=args.action_repeat)
    corrupt = CorruptFrames(env, family, level, np.random.default_rng([episode_seed, condition_index]),
                            crop_size=args.image_size)
    env = utils.FrameStack(corrupt, k=args.frame_stack)
    obs, done, total, decisions = env.reset(), False, 0.0, 0
    while not done:  # same loop as train.py evaluate()
        obs = utils.center_crop_image(obs, args.image_size)
        with utils.eval_mode(agent):
            action = agent.select_action(obs)
        obs, reward, done, _ = env.step(action)
        total += reward
        decisions += 1
    env.close()
    return total, decisions, corrupt.saturation, corrupt.box or ('', '')


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True).stdout.strip() or 'unknown'
    except OSError:
        return 'unknown'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run_dir', required=True, help='a train.py run directory (holds args.json and model/)')
    p.add_argument('--step', type=int, default=None, help='checkpoint step in decisions (default: last)')
    p.add_argument('--families', default=','.join(FAMILIES), help='comma list; clean is always included')
    p.add_argument('--episodes', type=int, default=len(EPISODE_SEEDS), help='use the first N episode seeds')
    p.add_argument('--out', default=None, help='CSV path (default: inside run_dir)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()

    families = [f for f in a.families.split(',') if f]
    unknown = sorted(set(families) - set(FAMILIES))
    if unknown:
        p.error('unknown families %s; choose from %s' % (unknown, ', '.join(FAMILIES)))
    if 'clean' not in families:
        families.insert(0, 'clean')  # the zero-severity point of every curve
    conditions = [i for i, (fam, _) in enumerate(CONDITIONS) if fam in families]
    seeds = EPISODE_SEEDS[:a.episodes]

    run_dir = Path(a.run_dir)
    device = torch.device(a.device)
    agent, args, step, hashes = load_run(run_dir, a.step, device)
    agent_name = 'ablation' if getattr(args, 'disable_contrastive', False) else 'curl'
    out = Path(a.out) if a.out else run_dir / ('robustness.csv' if a.step is None else
                                               'robustness_step%d.csv' % step)

    done = set()
    if out.is_file():
        with open(out, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if int(row['checkpoint_step']) != step:
                    sys.exit('%s holds rows for checkpoint %s, not %d. Use another --out.'
                             % (out, row['checkpoint_step'], step))
                done.add((int(row['condition_index']), int(row['episode_seed'])))
    todo = [(c, s) for c in conditions for s in seeds if (c, s) not in done]
    print('%s %s seed %d, checkpoint %d (%d env steps): %d episodes to run, %d already in %s' % (
        args.domain_name, agent_name, args.seed, step, step * args.action_repeat, len(todo),
        len(done), out), flush=True)

    started = time.time()
    new_file = not out.is_file()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for condition_index in conditions:
            family, level = CONDITIONS[condition_index]
            returns = []
            for episode_seed in seeds:
                if (condition_index, episode_seed) in done:
                    continue
                t0 = time.time()
                ret, decisions, saturation, box = run_episode(agent, args, condition_index, episode_seed)
                writer.writerow(dict(
                    task=args.domain_name, agent=agent_name, train_seed=args.seed, checkpoint_step=step,
                    env_steps=step * args.action_repeat, condition_index=condition_index, family=family,
                    level=level, episode_seed=episode_seed, decisions=decisions,
                    occlusion_top=box[0], occlusion_left=box[1], wall_s='%.3f' % (time.time() - t0),
                    saturation='%.6f' % saturation, **{'return': '%.4f' % ret}))
                f.flush()
                returns.append(ret)
            if returns:
                print('  %-10s %-6s mean return %8.2f over %d episodes' % (
                    family, level, float(np.mean(returns)), len(returns)), flush=True)

    meta_path = out.with_suffix('.meta.json')
    meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {'invocations': []}
    meta['invocations'].append(dict(
        finished=datetime.datetime.now().isoformat(timespec='seconds'), host=socket.gethostname(),
        platform=platform.platform(), git_commit=git_commit(), run_dir=str(run_dir),
        checkpoint_step=step, checkpoint_sha256=hashes, families=families, episode_seeds=list(seeds),
        episodes_run=len(todo), seconds=round(time.time() - started, 1), torch=torch.__version__,
        mujoco_gl=os.environ.get('MUJOCO_GL')))
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('Done in %.1f min -> %s' % ((time.time() - started) / 60, out))


if __name__ == '__main__':
    main()
