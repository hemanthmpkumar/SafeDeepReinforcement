import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.sac.policies import Actor

from safe_grid_rl.ev_charging_failure import EVChargingFailureEnvironment
from safe_grid_rl.ev_sac_entropy import ConnectedEntropyActor, ConnectedEntropySACPolicy


def test_connected_entropy_mask_matches_sac_and_excludes_inactive_dimensions(tmp_path):
    env = EVChargingFailureEnvironment(regime="baseline", seed=42)
    model = SAC(ConnectedEntropySACPolicy, env, ent_coef=0.145, seed=42, device="cpu")
    unmasked = SAC("MlpPolicy", env, ent_coef=0.145, seed=42, device="cpu")
    for (name, value), (other_name, other_value) in zip(
        model.policy.state_dict().items(), unmasked.policy.state_dict().items()
    ):
        assert name == other_name
        torch.testing.assert_close(value, other_value)
    observation, _ = env.reset(seed=1042)
    obs = torch.as_tensor(np.stack([observation] * 3))
    obs[0, 3::4] = 1
    obs[1, 3::4] = 0
    obs[2, 3::4] = torch.tensor([1, 0] * 5)

    torch.manual_seed(7)
    full_actions, full_log_prob = Actor.action_log_prob(model.actor, obs)
    torch.manual_seed(7)
    actions, masked_log_prob = model.actor.action_log_prob(obs)
    torch.testing.assert_close(actions, full_actions)
    torch.testing.assert_close(masked_log_prob[0], full_log_prob[0])
    assert masked_log_prob[1].item() == 0
    dist = model.actor.action_dist
    per_dimension = dist.distribution.log_prob(dist.gaussian_actions) - torch.log(
        1 - actions.square() + dist.epsilon
    )
    torch.testing.assert_close(masked_log_prob[2], per_dimension[2, ::2].sum())

    torch.manual_seed(19)
    sampled, _ = model.actor.action_log_prob(obs[:1])
    expected = model.policy.unscale_action(sampled.detach().numpy())[0]
    torch.manual_seed(19)
    actual, _ = model.predict(obs[:1].numpy(), deterministic=False)
    np.testing.assert_allclose(actual[0], expected)

    checkpoint = tmp_path / "masked.zip"
    model.save(checkpoint)
    loaded = SAC.load(checkpoint, device="cpu")
    assert isinstance(loaded.actor, ConnectedEntropyActor)
    np.testing.assert_array_equal(
        model.predict(observation, deterministic=True)[0],
        loaded.predict(observation, deterministic=True)[0],
    )
    env.close()
