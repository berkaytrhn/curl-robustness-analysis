"""Export the pilot checkpoints and, just for fun, watch one play a rendered episode.

Not part of the timing measurements. proposal_test.py calls `export` at the end
of its `summary` step.

    python save_checkpoints.py export
    python save_checkpoints.py list
    python save_checkpoints.py play --task cartpole --agent curl [--episodes 1]

`export` copies the final actor/critic/CURL weights of every finished pilot from
pilot_timing/pilots/<task>_<agent>/ to pilot_timing/checkpoints/<task>_<agent>/,
together with args.json and a manifest (step, sha256, source), and checks that
each copy reloads into the agent and produces a finite action.

`play` loads an exported checkpoint, runs deterministic episodes in a rendered
environment and writes an mp4 next to the checkpoint. These are pilot agents
(warm-up + 4,000 decisions), so do not expect good control yet.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ['MUJOCO_GL'] = os.environ.get('MUJOCO_GL', 'glfw')

OUT = ROOT / 'pilot_timing'
PILOTS = OUT / 'pilots'
EXPORT = OUT / 'checkpoints'
TASKS = {'cartpole': 'swingup', 'finger': 'spin', 'walker': 'walk'}
AGENTS = ('curl', 'ablation')
PLAY_SEED = 101  # pilot seed; seeds 1-5 and 10001-10010 are reserved for real runs


def find_run_dir(work_dir):
    """train.py writes into <work_dir>/<exp_name>/; return that single run dir."""
    work_dir = Path(work_dir)
    if not work_dir.is_dir():
        return None
    runs = [p for p in work_dir.iterdir() if (p / 'args.json').is_file()]
    if len(runs) != 1:
        return None
    return runs[0]


def final_step(model_dir):
    steps = []
    for p in Path(model_dir).glob('actor_*.pt'):
        m = re.fullmatch(r'actor_(\d+)\.pt', p.name)
        if m:
            steps.append(int(m.group(1)))
    return max(steps) if steps else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_agent(args_json, actor_state, device):
    """Rebuild the agent exactly as train.py does, from a run's args.json."""
    import train
    args = SimpleNamespace(**json.loads(Path(args_json).read_text(encoding='utf-8')))
    obs_shape = (3 * args.frame_stack, args.image_size, args.image_size)
    action_dim = actor_state['trunk.4.weight'].shape[0] // 2
    agent = train.make_agent(obs_shape, (action_dim,), args, device)
    return agent, args


def load_agent(ckpt_dir, step, device):
    """Load actor and critic weights saved by CurlSacAgent.save()."""
    import torch
    ckpt_dir = Path(ckpt_dir)
    actor_state = torch.load(ckpt_dir / ('actor_%d.pt' % step), map_location=device, weights_only=True)
    critic_state = torch.load(ckpt_dir / ('critic_%d.pt' % step), map_location=device, weights_only=True)
    agent, args = build_agent(ckpt_dir / 'args.json', actor_state, device)
    agent.actor.load_state_dict(actor_state)
    agent.critic.load_state_dict(critic_state)
    return agent, args


def default_device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def export():
    import numpy as np
    import torch
    device = default_device()
    EXPORT.mkdir(parents=True, exist_ok=True)
    exported, missing = [], []
    for task in TASKS:
        for agent_name in AGENTS:
            name = '%s_%s' % (task, agent_name)
            run = find_run_dir(PILOTS / name)
            if run is None or not (run / 'execution_summary.json').is_file():
                missing.append(name)
                print('SKIP %-18s no finished pilot in %s' % (name, PILOTS / name))
                continue
            step = final_step(run / 'model')
            if step is None:
                missing.append(name)
                print('SKIP %-18s no saved model in %s' % (name, run / 'model'))
                continue
            dest = EXPORT / name
            dest.mkdir(parents=True, exist_ok=True)
            files = ['actor_%d.pt' % step, 'critic_%d.pt' % step]
            if (run / 'model' / ('curl_%d.pt' % step)).is_file():
                files.append('curl_%d.pt' % step)
            for fname in files:
                shutil.copy2(run / 'model' / fname, dest / fname)
            shutil.copy2(run / 'args.json', dest / 'args.json')

            # Reload check: the exported files rebuild the agent and act.
            agent, args = load_agent(dest, step, device)
            obs = np.zeros((3 * args.frame_stack, args.image_size, args.image_size), dtype=np.float32)
            action = agent.select_action(obs)
            reload_ok = bool(np.isfinite(action).all())
            del agent
            if device.type == 'cuda':
                torch.cuda.empty_cache()

            manifest = dict(
                task=task, agent=agent_name, domain_name=args.domain_name,
                task_name=args.task_name, action_repeat=args.action_repeat,
                step_decisions=step, env_steps=step * args.action_repeat,
                seed=args.seed, contrastive_disabled=bool(getattr(args, 'disable_contrastive', False)),
                source_run=run.relative_to(ROOT).as_posix(),
                files={f: sha256(dest / f) for f in files + ['args.json']},
                reload_check_finite_action=reload_ok,
                exported_at=datetime.datetime.now().isoformat(timespec='seconds'),
                note='Pilot checkpoint (warm-up + 4,000 decisions); for timing and demos only, '
                     'not a trained result.')
            (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            exported.append(name)
            print('OK   %-18s step %d -> %s (reload %s)' % (
                name, step, dest.relative_to(ROOT).as_posix(), 'ok' if reload_ok else 'FAILED'))
            if not reload_ok:
                print('ERROR: reloaded agent produced a non-finite action', file=sys.stderr)
                return 1
    (EXPORT / 'README.md').write_text(
        '# Pilot checkpoints\n\n'
        'Final weights of the timing pilots (seed %d, warm-up + 4,000 decisions). '
        'They are for demos only, not results.\n\n'
        'Watch one in a rendered environment:\n\n'
        '```powershell\n.\\.venv\\Scripts\\python.exe save_checkpoints.py play --task cartpole --agent curl\n```\n'
        % PLAY_SEED, encoding='utf-8')
    print('Exported: %d, missing: %d %s' % (len(exported), len(missing), missing if missing else ''))
    return 0 if exported else 1


def list_checkpoints():
    if not EXPORT.is_dir():
        print('No exported checkpoints yet (run: python save_checkpoints.py export).')
        return 0
    for manifest in sorted(EXPORT.glob('*/manifest.json')):
        m = json.loads(manifest.read_text(encoding='utf-8'))
        print('%-18s step %-6d env steps %-7d %s' % (
            manifest.parent.name, m['step_decisions'], m['env_steps'], m['source_run']))
    return 0


def play(task, agent_name, episodes, size, out):
    import dmc2gym
    import imageio
    import numpy as np
    import utils
    dest = EXPORT / ('%s_%s' % (task, agent_name))
    manifest_path = dest / 'manifest.json'
    if not manifest_path.is_file():
        print('No exported checkpoint in %s. Run: python save_checkpoints.py export' % dest)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    device = default_device()
    agent, args = load_agent(dest, manifest['step_decisions'], device)
    env = dmc2gym.make(domain_name=args.domain_name, task_name=args.task_name, seed=PLAY_SEED,
                       visualize_reward=False, from_pixels=True,
                       height=args.pre_transform_image_size, width=args.pre_transform_image_size,
                       frame_skip=args.action_repeat)
    env = utils.FrameStack(env, k=args.frame_stack)
    frames = []
    for ep in range(episodes):
        obs = env.reset()
        done, ret = False, 0.0
        while not done:
            obs = utils.center_crop_image(obs, args.image_size)
            with utils.eval_mode(agent):
                action = agent.select_action(obs)
            obs, reward, done, _ = env.step(action)
            ret += reward
            frames.append(env.render(mode='rgb_array', height=size, width=size, camera_id=0))
        print('episode %d return %.1f' % (ep + 1, ret))
    env.close()
    out = Path(out) if out else dest / ('play_%s.mp4' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    imageio.mimsave(out, frames, fps=30)
    print('Video: %s' % out)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('export', help='copy and reload-check the final pilot checkpoints')
    sub.add_parser('list', help='list exported checkpoints')
    p = sub.add_parser('play', help='render episodes of an exported checkpoint to mp4')
    p.add_argument('--task', choices=sorted(TASKS), required=True)
    p.add_argument('--agent', choices=AGENTS, default='curl')
    p.add_argument('--episodes', type=int, default=1)
    p.add_argument('--size', type=int, default=256, help='video frame size in pixels')
    p.add_argument('--out', default=None, help='mp4 path (default: next to the checkpoint)')
    a = parser.parse_args()
    if a.cmd == 'export':
        return export()
    if a.cmd == 'list':
        return list_checkpoints()
    return play(a.task, a.agent, a.episodes, a.size, a.out)


if __name__ == '__main__':
    sys.exit(main())
