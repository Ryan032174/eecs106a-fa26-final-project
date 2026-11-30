"""New learning rewards preserve the frozen simulator/default and exact scoring."""
import dataclasses

import numpy as np
import pytest

from ppo.train import parse_args, experiment_config
from ur7e_bench.model import NOMINAL
from ur7e_bench.rl_env import URTrackingEnv, _reference


@pytest.mark.parametrize("task,cost", [("figure8", "position"), ("wrist", "pose")])
def test_tracking_changes_only_rewards_including_infeasible_wrist_reference(task, cost):
    ref = _reference(1.0, task)
    start = 0
    if task == "wrist":
        assert np.max(np.abs(ref.qd)) > np.pi  # Explicitly audit the infeasible high-speed region.
        start = min(int(np.argmax(np.max(np.abs(ref.qd), axis=1))), len(ref.t) - 48)
    sl = slice(start, start + 48)
    ref = dataclasses.replace(ref, t=ref.t[sl].copy() - ref.t[start],
                              **{key: getattr(ref, key)[sl].copy() for key in ("q", "qd", "qdd", "p")})
    results = []
    for mode in (None, "shaped", "tracking_shared_cost"):
        kwargs = {} if mode is None else {"reward_mode": mode}
        env = URTrackingEnv(task=task, cost=cost, randomize=False, plant=NOMINAL, sensor_noise_std=0, **kwargs)
        observations, rewards, states = [], [], []
        obs, _ = env.reset(options={"reference": ref, "sim_seed": 123})
        while True:
            observations.append(obs.copy())
            obs, reward, done, truncated, info = env.step(np.zeros(6))
            rewards.append(reward)
            states.append(env.sim.data.qpos.copy())
            if done:
                assert not truncated
                break
        results.append((observations, states, rewards, info))
        env.close()
    default, shaped, tracking = results
    for reference in (shaped, tracking):
        np.testing.assert_array_equal(default[0], reference[0])
        np.testing.assert_array_equal(default[1], reference[1])
        assert default[3] == reference[3]  # Includes exact objective, failures and violation counts.
    np.testing.assert_array_equal(default[2], shaped[2])
    assert tracking[2] != shaped[2]


def test_tracking_profile_keeps_exact_selection_and_standard_ppo_hyperparameters(tmp_path):
    default_args = parse_args(["--steps", "1000000", "--envs", "4", "--rollout-steps", "1000", "--batch-size", "1000"])
    assert default_args.reward == "shaped"
    default, _ = experiment_config(default_args, 0)
    tracking_args = parse_args(["--reward", "tracking_shared_cost", "--steps", "1000000", "--envs", "4",
                                "--rollout-steps", "1000", "--batch-size", "1000"])
    tracking, _ = experiment_config(tracking_args, 0)
    assert default["ppo"] == tracking["ppo"]
    assert default["selection"] == tracking["selection"]
    assert default["validation_conditions"] == tracking["validation_conditions"]
    assert default["failure_policy"] == tracking["failure_policy"]
    assert default["weights"] == tracking["weights"]
    assert default["constraint_penalty_weight"] == tracking["constraint_penalty_weight"] == 1000
    assert tracking["training_reward_parameters"]["raw_joint_reference_bonus"] is False
