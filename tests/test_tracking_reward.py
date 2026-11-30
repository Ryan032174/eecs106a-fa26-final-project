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
