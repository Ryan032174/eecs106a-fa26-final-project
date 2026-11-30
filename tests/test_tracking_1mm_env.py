"""New reward adapter preserves physics, observations, failures and exact scoring."""
import dataclasses
import json

import numpy as np
import pytest

from ppo import train as trainer
from ppo import train_reward_variant as variant
from ur7e_bench.model import NOMINAL
from ur7e_bench.rl_env import URTrackingEnv, _reference
from ur7e_bench.rl_env_1mm_bonus import URTracking1mmBonusEnv


def test_episode_resets_release_previous_simulators_without_waiting_for_gc():
    import weakref
    env = URTracking1mmBonusEnv(plant=NOMINAL, randomize=False)
    try:
        env.reset(options={"speed": 1.})
        old = weakref.ref(env.sim)
        env.reset(options={"speed": 1.})
        assert old() is None
    finally:
        env.close()


@pytest.mark.parametrize("task,cost", [("figure8", "position"), ("wrist", "pose")])
def test_streams_and_exact_scores_are_identical_with_measured_noise(task, cost):
    ref = _reference(1., task)
    start = min(int(np.argmax(np.max(np.abs(ref.qd), axis=1))), len(ref.t) - 48) if task == "wrist" else 0
    sl = slice(start, start + 48)
    ref = dataclasses.replace(ref, t=ref.t[sl] - ref.t[start],
                             **{key: getattr(ref, key)[sl].copy() for key in ("q", "qd", "qdd", "p")})
    a = URTrackingEnv(task=task, cost=cost, plant=NOMINAL, randomize=False, reward_mode="tracking_shared_cost")
    b = URTracking1mmBonusEnv(task=task, cost=cost, plant=NOMINAL, randomize=False)
    oa, _ = a.reset(options={"reference": ref, "sim_seed": 123})
    ob, _ = b.reset(options={"reference": ref, "sim_seed": 123})
    try:
        np.testing.assert_array_equal(oa, ob)
        while True:
            oa, ra, da, ta, ia = a.step(np.zeros(6))
            ob, rb, db, tb, ib = b.step(np.zeros(6))
            np.testing.assert_array_equal(oa, ob)
            np.testing.assert_array_equal(a.sim.data.qpos, b.sim.data.qpos)
            np.testing.assert_array_equal(a.sim.data.qvel, b.sim.data.qvel)
            assert (da, ta) == (db, tb)
            assert all(ib[key] == value for key, value in ia.items())
            assert np.isfinite(rb)
            if not db:
                assert sum(ib["reward_cost_components"].values()) == pytest.approx(ib["cost"], abs=1e-12)
            if da:
                break
        a.reset(options={"reference": ref, "sim_seed": 123})
        b.reset(options={"reference": ref, "sim_seed": 123})
        _, _, da, _, ia = a.step(np.full(6, np.nan))
        _, rb, db, _, ib = b.step(np.full(6, np.nan))
        assert da and db and rb == -5
        assert all(ib[key] == value for key, value in ia.items())
    finally:
        a.close()
        b.close()


def test_real_parallel_ppo_training_saves_standard_checkpoint_and_component_logs(tmp_path):
    from stable_baselines3 import PPO
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    original_factory = trainer.make_env
    args = variant.parse_args(["--steps", "8", "--envs", "2", "--rollout-steps", "2", "--batch-size", "4",
                               "--validation-conditions", "1", "--out-dir", str(tmp_path)])
    variant.run(args)
    assert trainer.make_env is original_factory
    pair = json.loads((tmp_path / "ppo_seed0_checkpoint.json").read_text())
    config = pair["config"]
    assert config["reward_mode"] == "tracking_1mm_bonus" and config["ppo_profile"] == "standard"
    assert config["policy_interface"] == "v1" and config["residual_base"] is None
    assert config["training_reward_parameters"]["fine_width_m"] == .001
    assert config["norm_reward"] and config["ppo"]["gamma"] == .98
    model = PPO.load(tmp_path / "ppo_seed0_final.zip", device="cpu")
    assert model.observation_space.shape == (90,)
    events = EventAccumulator(str(tmp_path / "tensorboard/ppo_seed0")).Reload()
    assert "reward_components/bonus_1mm" in events.Tags()["scalars"]
    manifest = json.loads((tmp_path / "ppo_seed0_manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["budget"]["transitions"] == 8
