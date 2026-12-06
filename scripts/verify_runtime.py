"""Exercise real pixel environments, CUDA updates, logs and checkpoint loading."""
import datetime
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MUJOCO_GL', 'glfw')
import dmc2gym
import imageio.v2 as imageio
import numpy as np
import torch


def main():
    started = time.perf_counter()
    output = ROOT / 'runs' / ('verification-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    output.mkdir(parents=True)
    assert torch.cuda.is_available(), 'CUDA is unavailable; do not accept a CPU fallback'
    x = torch.randn(64, 64, device='cuda', requires_grad=True)
    x.square().mean().backward()
    torch.cuda.synchronize()
    report = dict(python=sys.version, platform=platform.platform(),
                  gpu=torch.cuda.get_device_name(0), cuda_runtime=torch.version.cuda,
                  cuda_backward_pass=True,
                  packages={name: metadata.version(name) for name in (
                      'torch', 'torchvision', 'numpy', 'gym', 'dm-control', 'mujoco',
                      'dmc2gym', 'scikit-image', 'tensorboard')}, tasks=[])
    for domain, task, repeat in [('cartpole', 'swingup', 8), ('finger', 'spin', 2), ('walker', 'walk', 2)]:
        print('VERIFY: %s %s' % (domain, task), flush=True)
        env = dmc2gym.make(domain_name=domain, task_name=task, seed=1,
                           from_pixels=True, visualize_reward=False,
                           height=100, width=100, frame_skip=repeat)
        obs = env.reset()
        assert obs.shape == (3, 100, 100) and obs.dtype == np.uint8
        assert obs.max() > obs.min(), 'Blank rendering'
        imageio.imwrite(output / ('%s-%s.png' % (domain, task)), obs.transpose(1, 2, 0))
        _, reward, _, _ = env.step(env.action_space.sample())
        assert math.isfinite(reward)
        action_shape = env.action_space.shape
        env.close()
        command = [sys.executable, '-u', str(ROOT / 'train.py'),
                   '--domain_name', domain, '--task_name', task,
                   '--action_repeat', str(repeat), '--seed', '1', '--device', 'cuda',
                   '--num_train_steps', '128', '--init_steps', '32',
                   '--eval_freq', '64', '--num_eval_episodes', '1',
                   '--batch_size', '128', '--replay_buffer_capacity', '512',
                   '--log_interval', '16', '--save_model', '--save_tb', '--save_video',
                   '--work_dir', str(output / domain)]
        result = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        (output / (domain + '-console.log')).write_text(result.stdout, encoding='utf-8')
        print(result.stdout, flush=True)
        if result.returncode:
            raise RuntimeError('%s failed; see %s' % (domain, output))
        run = next((output / domain).iterdir())
        summary = json.loads((run / 'execution_summary.json').read_text())
        assert summary['completed'] and summary['gradient_updates'] == 96
        assert summary['device'] == 'cuda'
        evaluations = [json.loads(line) for line in (run / 'eval.log').read_text().splitlines()]
        assert [row['step'] for row in evaluations] == [0, 64, 128]
        training = [json.loads(line) for line in (run / 'train.log').read_text().splitlines()]
        for key in ('critic_loss', 'actor_loss', 'curl_loss'):
            values = [row[key] for row in training if key in row]
            assert values and all(math.isfinite(v) for v in values), key
        actor = torch.load(run / 'model' / 'actor_128.pt', map_location='cpu', weights_only=True)
        initial_actor = torch.load(run / 'model' / 'actor_0.pt', map_location='cpu', weights_only=True)
        assert all(torch.isfinite(v).all() for v in actor.values())
        assert any(not torch.equal(actor[k], initial_actor[k]) for k in actor), 'No parameter changes'
        assert list((run / 'tb').glob('events.out.tfevents.*'))
        assert (run / 'video' / '128.mp4').stat().st_size > 0
        # Reload actor/critic into the actual agent and perform a fresh action.
        import train
        from types import SimpleNamespace
        args = SimpleNamespace(**json.loads((run / 'args.json').read_text()))
        agent = train.make_agent((9, 84, 84), action_shape, args, torch.device('cuda'))
        agent.load(str(run / 'model'), 128)
        action = agent.select_action(np.tile(obs[:, 8:92, 8:92], (3, 1, 1)))
        assert np.isfinite(action).all()
        del agent
        torch.cuda.empty_cache()
        report['tasks'].append(dict(domain=domain, task=task,
                                    rendering=True, finite_losses=True,
                                    changed_actor_parameters=True, checkpoint_reload=True,
                                    evaluation_steps=[r['step'] for r in evaluations],
                                    run_dir=str(run), **summary))
    report['elapsed_seconds'] = time.perf_counter() - started
    report['success'] = True
    (output / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    docs = ROOT / 'docs'
    docs.mkdir(exist_ok=True)
    (docs / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('ALL CHECKS PASSED: ' + str(output), flush=True)


if __name__ == '__main__':
    main()
