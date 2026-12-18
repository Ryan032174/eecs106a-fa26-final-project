"""Physical scale, timing, and failure-tail checks for dense PPO rewards."""
import numpy as np
import pytest

from ur7e_bench.tracking_reward import (FAILURE_TERMINAL_COST, MAX_DECISION_COST,
                                        tracking_reward, pure_tracking_reward, multiscale_tracking_reward)


def test_shared_cost_tracking_reward_has_broad_and_fine_signal_and_bounded_failure():
    reward = multiscale_tracking_reward
    assert reward(0, .02) == pytest.approx(1.5)
    assert 0 < reward(.02**2, .02) < reward(.003**2, .02) < reward(.001**2, .02) < 1.5
    assert reward(.001**2, .02) - reward(.003**2, .02) > .2
    assert reward(0, .004) == pytest.approx(.3)
    assert 0 < reward(0, .02, violation_count=12) < reward(0, .02, violation_count=1) < 1.5
    assert reward(np.nan, .02, failed=True) == -5
    for cost in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            reward(cost, .02)


def test_tracking_pose_reward_retains_shared_orientation_cost():
    from ur7e_bench.metrics import stream_cost
    angle = .2
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    kwargs = dict(tcp_R=rotation, tcp_R_ref=np.eye(3))
    position = stream_cost(np.zeros(3), np.zeros(3), np.zeros(6), ori_lever_m=0, **kwargs)
    pose = stream_cost(np.zeros(3), np.zeros(3), np.zeros(6), ori_lever_m=.1, **kwargs)
    assert position == 0 and pose > 0
    assert multiscale_tracking_reward(pose, .02) < multiscale_tracking_reward(position, .02)


def test_pure_ppo_reward_is_dense_bounded_and_rewards_tracking_moving_targets():
    def value(error_m=0., q_error=0., velocity_error=0., duration=.02, failed=False):
        return pure_tracking_reward([error_m, 0, 0], np.zeros(3), np.full(6, q_error),
                                     np.zeros(6), np.full(6, velocity_error), np.zeros(6),
                                     np.zeros(6), np.zeros(6), duration, failed=failed)
    assert value() == pytest.approx(2.75)
    assert 0 < value(.1) < value(.01) < value(.001) < value()
    assert value(q_error=.03) < value(q_error=.003) < value()
    assert value(velocity_error=.2) < value(velocity_error=.02) < value()
    assert value(duration=.004) == pytest.approx(value() / 5)
    assert value(failed=True) == -5
    assert value(float("nan"), failed=True) == -5


def reward(error_mm=0, *, residual=None, previous_residual=None, duration_s=.02,
           violation_count=0, failed=False, remaining_decisions=0):
    return tracking_reward([error_mm / 1000, 0, 0], np.zeros(3), np.zeros(6),
                           np.zeros(6), np.zeros(6) if residual is None else residual,
                           previous_residual, duration_s, violation_count, failed,
                           remaining_decisions)


def test_millimetre_tracking_keeps_a_useful_gradient_near_zero():
    assert reward() == 0
    assert reward(1) == pytest.approx(-np.log(2))
    assert reward(10) < reward(1) < reward(.1) < reward(.01) < 0
    assert reward(-1) == reward(1)


def test_joint_tracking_disambiguates_joint_errors_even_at_the_same_tcp():
    measured = np.zeros(6)
    measured[1] = .01
    result = tracking_reward(np.zeros(3), np.zeros(3), measured, np.zeros(6),
                             np.zeros(6), None, .02)
    assert result == pytest.approx(-.05)


def test_cost_integrates_the_short_final_command_interval():
    full = reward(1)
    assert reward(1, duration_s=.004) == pytest.approx(full / 5)
    assert sum(reward(1, duration_s=.004) for _ in range(5)) == pytest.approx(full)
    assert reward(1, duration_s=0) == 0


def test_small_residual_and_residual_changes_have_distinct_penalties():
    action = np.zeros(6)
    action[0] = .02
    held = reward(residual=action, previous_residual=action)
    changed = reward(residual=action, previous_residual=np.zeros(6))
    assert held == pytest.approx(-.002)
    assert changed - held == pytest.approx(-.01)
    assert reward(residual=action) == changed


def test_constraints_and_extreme_finite_states_are_bounded():
    assert reward(violation_count=1) == pytest.approx(-5)
    assert reward(violation_count=12) == -MAX_DECISION_COST
    assert -MAX_DECISION_COST <= reward(1e300, residual=np.full(6, 1e300)) <= 0


def test_failure_padding_charges_the_maximum_missing_cost_and_terminal_cost():
    normal = reward(1)
    failed = reward(1, failed=True, remaining_decisions=3.5)
    assert failed == pytest.approx(normal - 3.5 * MAX_DECISION_COST - FAILURE_TERMINAL_COST)
    # Even the worst possible successful remaining rewards are preferable.
    assert failed < normal - 3.5 * MAX_DECISION_COST
    assert reward(failed=True, duration_s=0) == -FAILURE_TERMINAL_COST
    invalid = tracking_reward([np.nan, 0, 0], np.zeros(3), np.zeros(6), np.zeros(6),
                              np.zeros(6), None, .02, failed=True, remaining_decisions=2)
    assert invalid == -3 * MAX_DECISION_COST - FAILURE_TERMINAL_COST


@pytest.mark.parametrize("kwargs", [{"duration_s": -1}, {"duration_s": np.nan},
                                    {"remaining_decisions": -1}, {"violation_count": 13},
                                    {"violation_count": .5}])
def test_invalid_timing_and_constraint_counts_are_rejected(kwargs):
    with pytest.raises(ValueError):
        reward(**kwargs)


def test_rl_env_tracking_mode_trains_on_the_tracking_reward_and_still_reports_the_exact_objective():
    from ur7e_bench.rl_env import URTrackingEnv
    with pytest.raises(ValueError):
        URTrackingEnv(reward_mode="tracking", residual_base="PID+g")
    env = URTrackingEnv(seed=3, reward_mode="tracking")
    exact = URTrackingEnv(seed=3, reward_mode="exact")
    env.reset(options={"speed": 0.5})
    exact.reset(options={"speed": 0.5})
    rewards, total_exact = [], 0.0
    while True:
        a = np.zeros(6, dtype=np.float32)
        _, r, done, _, info = env.step(a)
        _, re, done_e, _, info_e = exact.step(a)
        rewards.append(r)
        total_exact += re
        assert done == done_e
        if done:
            break
    # Starts on the reference (near the 2.75 maximum); zero feedback then drifts, and the
    # reward falls with the tracking error but stays positive and bounded.
    assert all(np.isfinite(rewards)) and 0 < min(rewards) and max(rewards) <= 2.75 + 1e-9
    assert rewards[0] > 2.7 and np.mean(rewards[-10:]) < rewards[0]
    # Same rollout, same benchmark bookkeeping: the exact objective is unchanged by the reward mode.
    assert info["ppo_episode_cost"] == pytest.approx(info_e["ppo_episode_cost"])
    assert total_exact == pytest.approx(-info_e["ppo_episode_cost"])


def test_train_ppo_accepts_the_tracking_reward():
    from ppo.train import parse_args
    args = parse_args(["--reward", "tracking"])
    assert args.reward == "tracking"


def test_torque_interface_t1_env_and_controller_agree():
    """t1: same observation as v2, torque = nominal gravity-free inverse dynamics of the reference
    + TORQUE_ACTION_SCALE * action; the env runs UREnv in torque mode and the evaluation
    controller outputs the identical torque."""
    from ur7e_bench.controllers.learned import PolicyController
    from ur7e_bench.policy_interface import TORQUE_ACTION_SCALE, interface_spec
    from ur7e_bench.rl_env import URTrackingEnv
    assert interface_spec("t1")["output"] == "torque" and interface_spec("t1")["obs_dim"] == 96
    with pytest.raises(ValueError):
        URTrackingEnv(interface="t1", residual_base="PID+g")
    env = URTrackingEnv(seed=2, interface="t1", reward_mode="tracking")
    obs, _ = env.reset(options={"speed": 0.5})
    assert env.sim.mode == "torque" and obs.shape == (96,)

    class Fixed:
        def predict(self, o, deterministic=True):
            return np.full(6, 0.3, np.float32), None

    ctrl = PolicyController(Fixed(), interface="t1")
    assert ctrl.output == "torque"
    ctrl.reset(env.ref)
    tau = ctrl.act(env._last_obs, env.ref)
    q_r, qd_r, qdd_r = env.ref.at(env._last_obs.t)
    np.testing.assert_allclose(tau, env._dyn.inverse(q_r, qd_r, qdd_r) + float(np.float32(0.3)) * TORQUE_ACTION_SCALE, rtol=1e-12)
    # A joint-space PD expressed in the action space tracks the figure-8 without failing:
    # the parameterization can represent a working controller.
    done = False
    while not done:
        o = env._last_obs
        q_r, qd_r, _ = env.ref.at(o.t)
        w = np.array([1, 1, 1, .2, .2, .2])
        a = np.clip((1000 * w * (q_r - o.q) + 60 * w * (qd_r - o.qd)) / TORQUE_ACTION_SCALE, -1, 1)
        _, _, done, _, info = env.step(a.astype(np.float32))
    assert not info["failed"]
    assert info["speed_constraint_count"] == 0 and info["acceleration_constraint_count"] == 0


def test_train_ppo_accepts_the_torque_interface():
    from ppo.train import parse_args
    assert parse_args(["--interface", "t1", "--reward", "tracking"]).interface == "t1"


def test_torque_policies_are_validated_on_the_torque_interface(tmp_path):
    """Checkpoint selection must run torque policies in torque mode (a velocity-mode validation
    made every torque checkpoint fail, Nov 30). With PD-target actions (t2) the untrained policy
    is the fixed PD plus a tiny offset, which completes the path: 0 validation failures."""
    pytest.importorskip("stable_baselines3")
    import csv
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).parents[1]
    out = tmp_path / "t2"
    subprocess.run([sys.executable, str(root / "scripts/train_ppo.py"), "--task", "figure8", "--cost", "position",
                    "--reward", "tracking", "--interface", "t2", "--steps", "256", "--envs", "1",
                    "--rollout-steps", "128", "--batch-size", "128", "--eval-every", "128",
                    "--validation-conditions", "1", "--out-dir", str(out), "--overwrite"],
                   check=True, cwd=root, capture_output=True)
    rows = list(csv.DictReader(open(out / "ppo_seed0_validation.csv")))
    assert rows and int(float(rows[0]["failures"])) == 0, rows[0]
