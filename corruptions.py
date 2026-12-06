"""Evaluation-time observation corruptions (proposal v2, Section 5b and Table 2).

Each new rendered frame is corrupted once, before it enters the frame stack:
uint8 -> float in [0, 1] -> corruption -> clip to [0, 1] -> round -> uint8.
"""
import gym
import numpy as np

# (family, level). The position in this list (condition index) is part of the RNG seed,
# so never reorder it once results exist.
CONDITIONS = (
    ('clean', 0),
    ('noise', 0.02), ('noise', 0.05), ('noise', 0.10),
    ('brightness', -0.20), ('brightness', -0.10), ('brightness', 0.10), ('brightness', 0.20),
    ('contrast', 0.50), ('contrast', 0.75), ('contrast', 1.25), ('contrast', 1.50),
    ('occlusion', 27), ('occlusion', 42), ('occlusion', 53),
)
FAMILIES = ('clean', 'noise', 'brightness', 'contrast', 'occlusion')
# The level at which each family leaves the image unchanged (where the clean point goes on a plot).
IDENTITY_LEVEL = {'noise': 0.0, 'brightness': 0.0, 'contrast': 1.0, 'occlusion': 0}


def corrupt_frame(frame, family, level, rng=None, box=None):
    """Corrupt one (C, H, W) uint8 frame. Returns (corrupted uint8 frame, fraction of values clipped)."""
    if family == 'clean':
        return frame, 0.0
    x = frame.astype(np.float32) / 255.0
    if family == 'noise':          # new noise for every frame
        x += rng.normal(0.0, level, size=x.shape).astype(np.float32)
    elif family == 'brightness':   # x + b
        x += np.float32(level)
    elif family == 'contrast':     # 0.5 + c (x - 0.5), around the fixed midpoint 0.5
        x = np.float32(0.5) + np.float32(level) * (x - np.float32(0.5))
    elif family == 'occlusion':    # one black square on all RGB channels
        top, left = box
        x[:, top:top + level, left:left + level] = 0.0
    else:
        raise ValueError('unknown corruption family: %r' % (family,))
    clipped = np.count_nonzero((x < 0.0) | (x > 1.0)) / x.size
    np.clip(x, 0.0, 1.0, out=x)
    return np.rint(x * 255.0).astype(np.uint8), float(clipped)


class CorruptFrames(gym.Wrapper):
    """Goes between the dmc2gym env and utils.FrameStack, so every frame is corrupted exactly once."""

    def __init__(self, env, family, level, rng, crop_size=84):
        super().__init__(env)
        self._max_episode_steps = env._max_episode_steps  # FrameStack reads this private attribute
        self.family, self.level, self.rng = family, level, rng
        _, height, width = env.observation_space.shape
        self.crop_top, self.crop_left = (height - crop_size) // 2, (width - crop_size) // 2
        self.crop_size = crop_size
        self.box = None
        self.frames, self.clipped_sum = 0, 0.0

    def _corrupt(self, obs):
        obs, clipped = corrupt_frame(obs, self.family, self.level, self.rng, self.box)
        self.frames += 1
        self.clipped_sum += clipped
        return obs

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        if self.family == 'occlusion':  # drawn once per episode, inside the 84x84 centre crop the agent sees
            span = self.crop_size - self.level + 1
            self.box = (self.crop_top + int(self.rng.integers(0, span)),
                        self.crop_left + int(self.rng.integers(0, span)))
        return self._corrupt(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self._corrupt(obs), reward, done, info

    @property
    def saturation(self):
        """Mean fraction of pixel values clipped per frame so far in this episode."""
        return self.clipped_sum / max(self.frames, 1)
