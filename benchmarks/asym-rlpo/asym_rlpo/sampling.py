from typing import List, Optional, Tuple

import torch

from asym_rlpo.envs import Environment
from asym_rlpo.policies import Policy, RandomPolicy
from asym_rlpo.utils.convert import numpy2torch

from .data import Episode, Interaction


def sample_episode(
    env: Environment,
    policy: Optional[Policy] = None,
    *,
    render: bool = False,
) -> Episode:
    if policy is None:
        policy = RandomPolicy(env.action_space)

    with torch.no_grad():
        interactions: List[Interaction] = []

        done = False
        observation, latent, information = env.reset()
        policy.reset(numpy2torch(observation))

        if render:
            env.render()

        while True:
            action = policy.sample_action()
            next_observation, next_latent, reward, done, next_information = env.step(action)
            policy.step(torch.tensor(action), numpy2torch(next_observation))

            if render:
                env.render()

            interactions.append(
                Interaction(
                    observation=observation,
                    latent=latent,
                    action=action,
                    reward=reward,
                    information=information,
                )
            )

            if done:
                break

            latent = next_latent
            observation = next_observation
            information = next_information
    print([latent, observation, information])
    return Episode.from_interactions(interactions)


def sample_episodes(
    env: Environment,
    policy: Optional[Policy] = None,
    *,
    num_episodes: int,
    render: bool = False,
) -> List[Episode]:
    if policy is None:
        policy = RandomPolicy(env.action_space)

    return [
        sample_episode(env, policy, render=render) for _ in range(num_episodes)
    ]


def sample_episode_cmine(
    env: Environment,
    policy: Optional[Policy] = None,
    *,
    render: bool = False,
) -> Tuple[Episode, List[torch.Tensor]]:
    if policy is None:
        policy = RandomPolicy(env.action_space)

    with torch.no_grad():
        interactions: List[Interaction] = []
        hidden_states: List[torch.Tensor] = []

        done = False
        observation, latent, information = env.reset()
        policy.reset(numpy2torch(observation))

        if render:
            env.render()

        while True:
            action = policy.sample_action()
            next_observation, next_latent, reward, done, next_information = env.step(action)
            policy.step(torch.tensor(action), numpy2torch(next_observation))

            if render:
                env.render()
            
            z_t = policy.history_integrator.features.detach().clone()
            hidden_states.append(z_t)

            interactions.append(
                Interaction(
                    observation=observation,
                    latent=latent,
                    action=action,
                    reward=reward,
                    information=information,
                )
            )

            if done:
                break

            latent = next_latent
            observation = next_observation
            information = next_information
    print([latent, observation, information])
    return Episode.from_interactions(interactions), hidden_states


def sample_episodes_cmine(
    env: Environment,
    policy: Optional[Policy] = None,
    *,
    num_episodes: int,
    render: bool = False,
) -> List[Tuple[Episode, List[torch.Tensor]]]:
    if policy is None:
        policy = RandomPolicy(env.action_space)

    return [
        sample_episode_cmine(env, policy, render=render) for _ in range(num_episodes)
    ]

