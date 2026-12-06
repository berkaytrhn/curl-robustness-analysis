"""Checks for corruptions.py and evaluate_robustness.py. Uses only the seed-101 pilot checkpoints.

    python checks/check_robustness.py               # unit checks + checks on the pilot checkpoints
    python checks/check_robustness.py --unit_only   # corruption maths only (no GPU, no rendering)

Prints PASS/FAIL per check and exits with 1 if any check fails.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl' if sys.platform.startswith('linux') else 'glfw')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gym  # noqa: E402
import numpy as np  # noqa: E402

import utils  # noqa: E402
from corruptions import CONDITIONS, CorruptFrames, corrupt_frame  # noqa: E402

PILOT_DIR = ROOT / 'remote_proposal_results' / 'pilot_timing' / 'checkpoints'
CHECKS = []


def check(unit=True):
    def register(fn):
        CHECKS.append((fn, unit))
        return fn
    return register


def frame(value):
    return np.full((3, 100, 100), value, dtype=np.uint8)


class FakeEnv(gym.Env):
    """Returns constant frames: values[0] at reset, values[t] after step t."""

    def __init__(self, values):
        self.observation_space = gym.spaces.Box(0, 255, shape=(3, 100, 100), dtype=np.uint8)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self._max_episode_steps = len(values) - 1
        self.values, self.t = values, 0

    def reset(self):
        self.t = 0
        return frame(self.values[0])

    def step(self, action):
        self.t += 1
        return frame(self.values[self.t]), 0.0, self.t == self._max_episode_steps, {}


# ---------------------------------------------------------------- unit checks (no GPU, no rendering)

@check()
def clean_is_identity():
    x = np.random.default_rng(0).integers(0, 256, (3, 100, 100), dtype=np.uint8)
    y, clipped = corrupt_frame(x, 'clean', 0)
    assert np.array_equal(x, y) and clipped == 0.0


@check()
def noise_has_requested_std():
    for sigma in (0.02, 0.05, 0.10):
        y, _ = corrupt_frame(frame(128), 'noise', sigma, rng=np.random.default_rng(1))
        diff = (y.astype(np.float64) - 128) / 255.0
        assert abs(diff.std() - sigma) < 0.002 and abs(diff.mean()) < 0.002, (sigma, diff.std(), diff.mean())


@check()
def brightness_shift_and_saturation():
    y, clipped = corrupt_frame(frame(100), 'brightness', 0.20)
    assert abs(int(y[0, 0, 0]) - 151) <= 1 and clipped == 0.0      # 100 + 51
    y, _ = corrupt_frame(frame(100), 'brightness', -0.10)
    assert abs(int(y[0, 0, 0]) - 74.5) <= 1                          # 100 - 25.5
    y, clipped = corrupt_frame(frame(255), 'brightness', 0.20)
    assert y.min() == 255 and clipped == 1.0                         # every value clipped


@check()
def contrast_around_fixed_midpoint():
    y, _ = corrupt_frame(frame(200), 'contrast', 1.50)
    assert abs(int(y[0, 0, 0]) - 236.25) <= 1                        # 255 * (0.5 + 1.5 * (200/255 - 0.5))
    y, _ = corrupt_frame(frame(0), 'contrast', 0.50)
    assert abs(int(y[0, 0, 0]) - 63.75) <= 1                         # 255 * 0.25
    y, _ = corrupt_frame(frame(128), 'contrast', 1.25)
    assert abs(int(y[0, 0, 0]) - 128) <= 1                           # the midpoint stays put


@check()
def occlusion_square_inside_center_crop():
    for size in (27, 42, 53):
        for seed in range(20):
            wrapped = CorruptFrames(FakeEnv([255, 255]), 'occlusion', size, np.random.default_rng(seed))
            y = wrapped.reset()
            top, left = wrapped.box
            assert 8 <= top and top + size <= 92 and 8 <= left and left + size <= 92, (size, wrapped.box)
            assert np.count_nonzero(y == 0) == 3 * size * size
            assert (y[:, top:top + size, left:left + size] == 0).all()


@check()
def occlusion_position_fixed_within_episode():
    wrapped = CorruptFrames(FakeEnv([255] * 6), 'occlusion', 42, np.random.default_rng(3))
    wrapped.reset()
    box = wrapped.box
    for _ in range(5):
        y, *_ = wrapped.step(np.zeros(1))
        assert wrapped.box == box and (y[:, box[0]:box[0] + 42, box[1]:box[1] + 42] == 0).all()


@check()
def each_frame_corrupted_once_before_stack():
    corrupt = CorruptFrames(FakeEnv([100, 50, 50]), 'brightness', 0.10, np.random.default_rng(0))
    stacked = utils.FrameStack(corrupt, k=3)
    once_100 = int(corrupt_frame(frame(100), 'brightness', 0.10)[0][0, 0, 0])
    once_50 = int(corrupt_frame(frame(50), 'brightness', 0.10)[0][0, 0, 0])
    obs = stacked.reset()   # the reset frame is duplicated 3 times, but corrupted only once
    assert [int(obs[3 * i, 0, 0]) for i in range(3)] == [once_100] * 3 and corrupt.frames == 1
    obs, *_ = stacked.step(np.zeros(1))
    assert [int(obs[3 * i, 0, 0]) for i in range(3)] == [once_100, once_100, once_50] and corrupt.frames == 2


@check()
def same_seed_gives_same_noise_stream():
    def frames(condition_index):
        family, level = CONDITIONS[condition_index]
        wrapped = CorruptFrames(FakeEnv([128] * 5), family, level, np.random.default_rng([10001, condition_index]))
        out = [wrapped.reset()]
        out += [wrapped.step(np.zeros(1))[0] for _ in range(4)]
        return np.stack(out)
    a, b, other = frames(2), frames(2), frames(3)
    assert np.array_equal(a, b) and not np.array_equal(a, other)
    assert not np.array_equal(a[0], a[1])   # noise is redrawn every frame


# ---------------------------------------------------------------- checks on the pilot checkpoints

def pilot(name):
    path = PILOT_DIR / name
    assert (path / 'args.json').is_file(), 'missing pilot checkpoint %s' % path
    return path


def first_state(domain, task, seed, action_repeat):
    import dmc2gym
    env = dmc2gym.make(domain_name=domain, task_name=task, seed=seed, visualize_reward=False,
                       from_pixels=True, height=100, width=100, frame_skip=action_repeat)
    env.reset()
    return env, env.unwrapped._env.physics.get_state().copy()


@check(unit=False)
def checkpoint_holds_encoder_weights():
    import torch
    state = torch.load(pilot('walker_curl') / 'actor_5000.pt', map_location='cpu', weights_only=True)
    assert any(k.startswith('encoder.convs.') for k in state), sorted(state)[:5]


@check(unit=False)
def fresh_env_per_episode_seed():
    _, a = first_state('walker', 'walk', 10001, 2)
    _, b = first_state('walker', 'walk', 10001, 2)
    env, c = first_state('walker', 'walk', 10002, 2)
    assert np.array_equal(a, b), 'same episode seed must give the same initial state'
    assert not np.array_equal(a, c), 'different episode seeds must give different initial states'
    # Why the evaluator builds a new env per episode: env.seed() does not reseed the task's RNG.
    env.seed(10002)
    env.reset()
    assert not np.array_equal(env.unwrapped._env.physics.get_state(), c)


@check(unit=False)
def clean_condition_matches_train_evaluate():
    import dmc2gym
    import torch
    import train
    from evaluate_robustness import load_run, run_episode
    from logger import Logger
    from video import VideoRecorder
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    agent, args, _, _ = load_run(pilot('cartpole_curl'), None, device)
    ours, decisions, saturation, _ = run_episode(agent, args, 0, 10001)
    env = utils.FrameStack(dmc2gym.make(
        domain_name=args.domain_name, task_name=args.task_name, seed=10001, visualize_reward=False,
        from_pixels=True, height=100, width=100, frame_skip=args.action_repeat), k=args.frame_stack)
    with tempfile.TemporaryDirectory() as tmp:
        logger = Logger(tmp, use_tb=False)
        train.evaluate(env, agent, VideoRecorder(None), 1, logger, 0, args)
        rows = [json.loads(line) for line in open(os.path.join(tmp, 'eval.log'))]
    reference = rows[-1]['mean_episode_reward']
    assert decisions == 125 and saturation == 0.0
    assert abs(ours - reference) < 1e-6, (ours, reference)


@check(unit=False)
def evaluator_end_to_end_resume_and_pairing():
    with tempfile.TemporaryDirectory() as tmp:
        outputs = {}
        for name in ('cartpole_curl', 'cartpole_ablation'):
            out = Path(tmp) / (name + '.csv')
            cmd = [sys.executable, str(ROOT / 'evaluate_robustness.py'), '--run_dir', str(pilot(name)),
                   '--families', 'noise,occlusion', '--episodes', '2', '--out', str(out)]
            for _ in range(2):  # the second call must find everything done
                subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
            with open(out, newline='') as f:
                outputs[name] = list(csv.DictReader(f))
        curl, ablation = outputs['cartpole_curl'], outputs['cartpole_ablation']
        assert len(curl) == len(ablation) == (1 + 3 + 3) * 2, (len(curl), len(ablation))
        assert {r['agent'] for r in curl} == {'curl'} and {r['agent'] for r in ablation} == {'ablation'}
        key = lambda r: (r['condition_index'], r['episode_seed'])  # noqa: E731
        boxes = {key(r): (r['occlusion_top'], r['occlusion_left']) for r in curl if r['family'] == 'occlusion'}
        assert boxes == {key(r): (r['occlusion_top'], r['occlusion_left'])
                         for r in ablation if r['family'] == 'occlusion'}, 'occlusion not paired'
        assert all(int(r['decisions']) == 125 for r in curl + ablation)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--unit_only', action='store_true')
    a = p.parse_args()
    failed = 0
    for fn, unit in CHECKS:
        if a.unit_only and not unit:
            continue
        try:
            fn()
            print('PASS', fn.__name__, flush=True)
        except Exception:  # noqa: BLE001 - report every failing check
            failed += 1
            print('FAIL', fn.__name__)
            traceback.print_exc()
    print('%d failed' % failed if failed else 'ALL CHECKS PASSED')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
