import optuna
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
import torch.nn as nn

def evaulate():
    # env = gym.make("LinearEnv-v0", render_mode='human')
    env = make_vec_env("LinearEnv-v0", n_envs=48, env_kwargs={'render_mode': 'human'})
    model = PPO(
        env=env,
        policy='MlpPolicy',
        batch_size=32,
        n_steps=1024,
        gamma=0.9999,
        learning_rate=0.00802693351163763,
        ent_coef=0.028434508091689466,
        clip_range=0.1,
        n_epochs=20,
        gae_lambda=0.95,
        max_grad_norm=5,
        vf_coef=0.9433322454409672,
        policy_kwargs={
            'net_arch': dict(pi=[], vf=[]),
            'activation_fn': nn.Identity
        }
    )

    # model = A2C("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=10000)
    #
    vec_env = model.get_env()
    obs = vec_env.reset()
    #
    print(evaluate_policy(model, env, n_eval_episodes=1, deterministic=True))
    #
    # for i in range(10):
    #     action, _state = model.predict(obs, deterministic=True)
    #     obs, reward, done, info = vec_env.step(action)
    #     vec_env.render()
    #
    # plt.show()
    # VecEnv resets automatically
    # if done:
    #   obs = vec_env.reset()


def plot_param_importance():
    study = optuna.load_study(study_name="no-name-c2857b20-d7a2-4d38-bcf4-30a10ab47dfe", storage=None)
    optuna.visualization.plot_param_importances(study)


if __name__ == '__main__':
    plot_param_importance()