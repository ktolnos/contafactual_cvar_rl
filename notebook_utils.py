import math

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

from buffers import ReplayBuffer
from onehot import OneHotDist


def _show(arg):
    if isinstance(arg, torch.Tensor):
        display(pd.DataFrame(arg.detach().to(torch.float32).numpy()))
    elif arg is None:
        print('None')
    else:
        display(arg)


def show(*args, **kwargs):
    for arg in args:
        _show(arg)

    for k, v in kwargs.items():
        print(k)
        _show(v)


def evaluate_policy(policy: torch.nn.Module, env: gym.Env, eval_eps: int = 10, sample: bool = True,
                    render: bool = True) -> None:
    observed_cr = set()
    with torch.no_grad():
        for ep in range(eval_eps):
            finished = False
            state, _ = env.reset()
            state = torch.from_numpy(state).to(torch.float32)
            cumulative_reward = 0
            while not finished:
                logits = policy(state)

                if sample:
                    action = OneHotDist(logits=logits).sample()
                else:
                    action = OneHotDist(logits=logits).mode()
                action_index = torch.argmax(action).item()
                state, r, finished, *_ = env.step(np.int64(action_index))
                state = torch.from_numpy(state).to(torch.float32)
                cumulative_reward += r
                if render:
                    env.render()
            if cumulative_reward not in observed_cr:
                observed_cr.add(cumulative_reward)
                plt.show()
            else:
                plt.close()
            print(cumulative_reward)


def collect_experience(env: gym.Env, episodes: int, trajectory_length: int, device: torch.device,
                       sample: bool = True) -> ReplayBuffer:
    buffer = ReplayBuffer(
        buffer_size=trajectory_length * episodes,
        observation_space=gym.spaces.Box(low=-math.inf, high=math.inf, shape=(env.observation_space.shape[0] + 1,)),
        # observation_space=env.observation_space,
        action_space=env.action_space,
        handle_timeout_termination=False,
        device=device,
    )

    for ep in range(episodes):
        finished = False
        cumulative_reward = 0
        state, _ = env.reset()
        state = np.append(state, cumulative_reward)
        while not finished:
            if sample:
                action = env.action_space.sample()
            else:
                action = np.int64(0)
            new_state, reward, done, truncated, info = env.step(action)
            cumulative_reward += reward
            new_state = np.append(new_state, cumulative_reward)
            finished = done or truncated
            buffer.add(state, new_state, action, reward, finished, [info])
            state = new_state
            if ep == 0:
                env.render()
    return buffer
