import math
from typing import Optional

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


class LinearEnv(gym.Env):
    start = np.zeros((3,), dtype=np.float32)
    observation_space = gym.spaces.Box(low=-1.1, high=1.1, shape=(3,))
    render_mode = None
    metadata = {"render_modes": ["human"], "render_fps": 10000, "trajectory_length": 10}
    _traj_len_to_reward_coef = {
        10: 2/3, #TODO balance actions
        # 100: 0.37185, Untuned
        # 1000: 3.746875,
    }
    _prev_pos = start

    def __init__(self, **kwargs):
        self.position = self.start
        self.actions = [-1, 1]
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.ax = None
        self.render_mode = kwargs.get('render_mode', 'human')
        self.trajectory_length = kwargs.get('trajectory_length', 10)
        assert self.trajectory_length in self._traj_len_to_reward_coef
        self._reward_linear_coef = self._traj_len_to_reward_coef[self.trajectory_length]
        self._first_coef = 2.0 / (self.trajectory_length - 1)

    def step(self, action: int):
        assert self.action_space.contains(action)
        reward = self.position[0] - self._reward_linear_coef * self.position[1]

        delta = self.actions[action]
        self.position = np.copy(self.position)
        self.position += [
            self._first_coef * self.position[1],
            delta / self.trajectory_length,
            1 / self.trajectory_length
        ]
        done = self.__is_finished()
        assert self.observation_space.contains(self.position), self.position
        return self.position, reward, done, False, dict()

    def reset(self,
              *,
              seed: Optional[int] = None,
              options: Optional[dict] = None,
              ):
        self.position = np.copy(self.start)
        self._prev_pos = self.position
        self.ax = None

        return self.position, dict()

    def render(self):
        if self.ax is None:
            fig = plt.figure()
            self.ax = fig.gca()
            plt.viridis()

        self.ax.scatter(
            self.position[0],
            self.position[1],
            c=self.position[2],
            norm=matplotlib.colors.Normalize(vmin=0, vmax=self.trajectory_length),
            s=4
        )
        colors = plt.cm.viridis([
            self._prev_pos[2], self.position[2]
        ])
        self.ax.plot(
            [self._prev_pos[0], self.position[0]],
            [self._prev_pos[1], self.position[1]],
            c=colors[0]
        )
        self._prev_pos = self.position

    def close(self):
        ...

    def __is_finished(self):
        return bool(self.position[2] >= 1)

# gym.envs.registration.register(
#     id='LinearEnv-v0',
#     entry_point=lambda render_mode: LinearEnv(render_mode=render_mode),
#     kwargs={'render_mode': None},
#     max_episode_steps=trajectory_length,
# )
