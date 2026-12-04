from __future__ import annotations

import torch
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import Actor, SACPolicy


class ConnectedEntropyActor(Actor):
    """Apply SAC's entropy term only to currently connected EV actions."""

    def action_log_prob(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actions, _ = super().action_log_prob(obs)
        distribution = self.action_dist
        if (
            not isinstance(distribution, SquashedDiagGaussianDistribution)
            or distribution.distribution is None
            or distribution.gaussian_actions is None
        ):
            raise TypeError("Connected entropy requires the squashed diagonal Gaussian actor.")
        if obs.ndim != 2 or obs.shape[1] != 3 + 4 * actions.shape[1]:
            raise ValueError("Expected three global features followed by four features per EV.")
        connected = obs[:, 3::4]
        log_prob_per_action = (
            distribution.distribution.log_prob(distribution.gaussian_actions)
            - torch.log(1 - actions.square() + distribution.epsilon)
        )
        return actions, (log_prob_per_action * connected).sum(dim=1)


class ConnectedEntropySACPolicy(SACPolicy):
    def make_actor(self, features_extractor: BaseFeaturesExtractor | None = None) -> Actor:
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return ConnectedEntropyActor(**actor_kwargs).to(self.device)
