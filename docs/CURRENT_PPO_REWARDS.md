# Historical experimental PPO rewards and training results

This report records the earlier `tracking-v3` experiment, not the frozen Nov 26
integration benchmark. That experiment used placeholder noise and a 1.0 kg
gripper. Its results must not be combined with the frozen tables. After the
Nov 27 integration, the default trainer uses integration's shared environment
and objective; the archived direct-action policies use explicit experimental
adapters. See [the SAC integration audit](../sac/reports/INTEGRATION_AUDIT.md).

This report describes the completed circle tracking experiment in
`ppo/models/ppo_pure_circle_1p5m_seed0`, using the `pure_ppo` command interface and
`tracking-v3` reward. Training completed exactly 1,500,000 transitions. The policy
selected by validation achieved 0.521 mm mean TCP RMSE (L2) across 16 held-out episodes.
These results describe one training seed in simulation.

## Policy and robot interface

The algorithm is standard Stable-Baselines3 PPO. The policy supplies the entire
six-joint velocity command:

```text
u = 1.0 rad/s * clip(action, -1, 1)
```

There is no reference-velocity feedforward, PI/PID/MPC correction, teacher policy,
imitation loss, or pretrained initialization in this run. The robot's shared
inner velocity servo remains part of the simulated plant. Pure PPO here refers
to the learned outer controller; it does not remove the robot's inner servo.

The policy decides at 50 Hz and holds its full command for 20 ms. The shared
servo updates at 500 Hz and physics integrates at 1 kHz. A final decision interval
may be shorter. The action range of +/-1 rad/s covers this circle reference;
it should be checked again before applying the configuration to a faster task.

## Current reward equation

Define the errors at the end of the executed decision interval:

```text
Ep = sum over XYZ of (TCP position - reference position)^2       [m^2]
Eq = mean over 6 joints of (q - q_ref)^2                         [rad^2]
Ev = mean over 6 joints of (qd - qd_ref)^2                       [(rad/s)^2]
```

The position error is a squared spatial norm. Joint and velocity errors are
means across the six joints, rather than sums. This distinction affects scaling.

For a successful interval, the implementation computes:

```text
T = exp(-Eq / 0.03^2)
    + exp(-Ep / 0.02^2)
    + 0.5 * exp(-Ep / 0.003^2)
    + 0.25 * exp(-Ev / 0.2^2)

C = 0.002 * sum(action^2)
    + 0.01 * sum((action - previous_action)^2)
    + 0.1 * number_of_constraint_violations

raw_reward = T * exp(-C) * executed_interval_seconds / 0.02
```

| Component | Weight | Error scale | Purpose |
|---|---:|---:|---|
| Joint position tracking | 1.0 | 0.03 rad joint RMS | Encourage the intended joint configuration, including joints with little TCP position effect |
| Broad TCP tracking | 1.0 | 20 mm spatial error | Provide acquisition signal away from the trajectory |
| Fine TCP tracking | 0.5 | 3 mm spatial error | Reward precision close to the trajectory |
| Joint velocity tracking | 0.25 | 0.2 rad/s joint RMS | Encourage following a moving target |
| Action magnitude | 0.002 inside C | Normalized action | Mildly discourage unnecessary command magnitude |
| Action change | 0.01 inside C | Normalized action difference | Encourage smoother commands |
| Constraint violations | 0.1 inside C | Count of violating joint/inequality pairs | Reduce reward for infeasible requested commands |

Each kernel reaches its maximum at zero error and falls to exp(-1) of that
maximum at its listed error scale. These scales are reward widths, not hard
tracking tolerances or guaranteed achieved accuracy.

Successful raw rewards lie between zero and 2.75 for a full interval. The maximum
requires zero tracking errors and zero regularization. A moving target generally
requires a nonzero command, so its attainable reward is slightly below 2.75.
One constraint violation multiplies the reward by about 0.905, independently of
the other regularization factors. The penalty is multiplicative, not a subtraction
of 0.1 reward units.

The reward samples endpoint tracking error; it does not integrate this tracking
equation over all ten inner stream samples. The duration factor accounts for
shorter intervals. Physical benchmark costs are still accumulated at 500 Hz.

## Failure and constraint handling

A failed decision receives raw reward -5, replacing its usual tracking reward.
The common failure guards include invalid commands or nonfinite state/cost,
joint tracking error above 0.5 rad, and stream benchmark cost at least 0.05.
Failure terminates the episode without value bootstrapping.

Positive successful rewards mean early termination cannot avoid a sequence of
negative successful-step costs. However, the -5 penalty is not a mathematical
guarantee that every failed episode has lower total return than every successful
episode of another length or trajectory. Validation therefore ranks failure
count before tracking accuracy.

Constraint checks examine the requested command before actuator clipping:

```text
abs(u_j) <= pi rad/s
abs(50 * (u_j + estimated_offset_j - measured_velocity_j)) <= 40 rad/s^2
```

There are up to twelve violating joint/inequality pairs per decision. The offset
estimate uses measured history, not hidden plant parameters. The shared numerical
tolerances are 1e-5 rad/s and 5e-4 rad/s^2.

These are soft learning penalties. Actuator limits remain in the simulator, but
the reward does not guarantee hard command-constraint satisfaction. Zero observed
violations applies to the evaluated episodes.

## Learning reward versus reported benchmark cost

The training objective above differs from the original benchmark objective.
The benchmark still measures TCP error, effort, torque changes, and failures.
For this position-only experiment its per-stream cost is:

```text
cost = squared TCP position error
       + 1e-9 * squared servo torque norm
       + 1e-6 * squared adjacent torque-change norm
```

The current learning reward does not directly penalize torque or orientation.
Joint tracking indirectly encourages the reference orientation, but it is not
an explicit orientation reward. Command smoothness is also not the same quantity
as torque smoothness.

The saved `constraint_penalty_weight=1000` applies to the separately reported
legacy benchmark metric `ppo_episode_cost`. It does not replace the new reward's
0.1 constraint coefficient. Likewise, `PPO_REWARD_SCALE=10000` belongs to the
benchmark accounting, not to the `tracking-v3` formula.

`learning_episode_return` and `rollout/ep_rew_mean` describe the new raw rewards.
They are not equal to negative `ppo_episode_cost`. Compare old and new policies
using full-trajectory physical errors and failure counts, rather than raw returns.

## Normalization and observations

Reward normalization remains enabled, with reward clipping disabled. PPO optimizes
normalized rewards; the equation above and logged episode returns use raw reward
units. Normalization uses running discounted-return variance with gamma 0.98,
so normalized reward magnitudes can change during training.

Observation normalization now uses fixed physical scales instead of running
means and variances. The 90 features are:

| Slice | Feature |
|---|---|
| 0:6 | Joint position error / 0.05 rad |
| 6:12 | Reference joint velocity in rad/s |
| 12:18 | Measured joint position / pi |
| 18:24 | Measured joint velocity in rad/s |
| 24:84 | Ten future joint displacements relative to the current reference / 0.05 rad |
| 84:90 | Previous clipped normalized action |

Preview covers +20 through +200 ms. Measurements include position noise of
1e-4 rad and velocity noise of 1e-3 rad/s. Reward calculation uses simulator state;
the actor receives the noisy measurements. Matching checkpoint metadata is
essential: old and new policies have the same input dimension but different
feature meanings and command mappings. Use `load_ppo` to restore the correct pair.

## Training setup

| Setting | Current value |
|---|---|
| Training seed | 0 |
| Total transitions | 1,500,000 |
| Parallel environments | 8 |
| Rollout length per environment | 250 decisions |
| Transitions per PPO update | 2,000 |
| Minibatch size | 500 |
| Maximum epochs per update | 10 |
| Actor and critic | Separate 128 x 128 hidden layers |
| Learning rate | Linear decrease from 3e-4 to 3e-5 |
| Discount factor | 0.98 |
| GAE lambda | 0.95 |
| PPO clipping | 0.2 |
| Target KL | 0.02 |
| Entropy coefficient | 0 |
| Initial Gaussian log standard deviation | -1.8, corresponding to std about 0.165 |

Training uses fragments of up to 128 decisions, or 2.56 s. Eighty percent of
resets choose a random reference phase and perturb joint position with standard
deviation 0.015 rad and velocity with standard deviation 0.03 rad/s. Other resets
start at the trajectory beginning from rest. These are training-state resets;
they do not supply controller actions or supervised targets.

A fragment's artificial time limit returns `truncated=True` so PPO bootstraps
the critic. Actual reference completion is terminal. Full validation and test
episodes always start from rest and run without these fragment limits.

Plants are sampled over the original friction, gripper-mass, and 0 to 1.5 kg
payload ranges. Each compiled plant is reused across eight training fragments,
with state and measurement noise reset each time. This saves compilation work
and introduces correlation between those fragments. Training speeds are
0.25, 0.4, 0.55, 0.7, 0.85, and 1.0.

## Completed results

Validation uses six fixed conditions, separate from the final held-out plants.
Checkpoint selection first minimizes failures, then mean squared TCP RMSE.
The selected checkpoint is from 1,200,000 transitions, with mean validation RMSE
0.584 mm. The final checkpoint at 1,500,000 transitions has validation RMSE
0.748 mm. Training completed the requested budget; deployment uses the better
validation checkpoint rather than automatically using the last update.

The following full-trajectory evaluations compare that selected policy with the
previous selected PPO on the same current plant model, references, and noise seeds:

| Scenario | Episodes per policy | Previous mean RMSE | New mean RMSE | New worst peak error | Previous failures | New failures |
|---|---:|---:|---:|---:|---:|---:|
| Held-out randomized plants | 16 | 40.990 mm | 0.521 mm | 1.388 mm | 0 | 0 |
| Nominal plant | 4 | 60.219 mm | 0.923 mm | 1.868 mm | 0 | 0 |
| Extra 2 kg payload | 4 | 102.974 mm | 0.949 mm | 1.728 mm | 2 | 0 |

The new policy had zero speed or acceleration command-constraint violations
across these 24 episodes. Evaluation uses speeds 0.25, 0.5, 0.75, and 1.0;
0.5 and 0.75 interpolate between the discrete training speeds. Mean RMSE is the
arithmetic mean of per-episode spatial RMSEs, not a pooled sample-weighted RMSE.
Previous-policy errors in the 2 kg scenario include failed trajectory prefixes;
their failure count must be considered alongside those errors.

## Important interpretation points

- These results establish performance on the tested circle task. Figure-eight,
  wrist, arbitrary paths, and physical hardware need their own evaluation.
- Only one training seed was run. Multiple seeds are needed to assess training
  reliability and variation in final accuracy.
- Reward design, inputs, action mapping, reset distribution, network size, and
  optimization settings changed together. The measured improvement cannot be
  attributed to one change without controlled ablation experiments.
- Exponential kernels become small far from their target. Random-phase resets
  keep acquisition states near useful reward gradients; recovery from much
  larger disturbances remains a separate test.
- Raw episode returns depend on fragment length and starting phase. Rising
  return alone is not sufficient evidence of improved full-trajectory tracking.
- Gamma 0.98 emphasizes approximately the next second of reward at 50 Hz.
  It is not an undiscounted whole-trajectory cost objective.
- Deterministic evaluation removes Gaussian action sampling. Training rollout
  performance and deterministic checkpoint performance should be read separately.
- The simulator's servo parameters, friction, mounting, and inertias require
  hardware validation before transferring the numerical accuracy claims.

## Files and monitoring

Reward implementation: [tracking_reward.py](../ur7e_bench/tracking_reward.py).
Environment integration: [rl_env.py](../ur7e_bench/rl_env.py).
Training and selection: [ppo/train.py](../ppo/train.py) (wrapper: `scripts/train_ppo.py`).

Run artifacts are in `ppo/models/ppo_pure_circle_1p5m_seed0/`:

- `ppo_seed0.zip`: selected policy; load with its checkpoint JSON and VecNormalize file.
- `ppo_seed0_final.zip`: final-update policy, with its own matching companion files.
- `ppo_seed0_manifest.json`: configuration, source hashes, budget, and checkpoint history.
- `ppo_seed0_validation.csv`: validation learning curve.
- `evaluation_episodes.csv` and `evaluation_summary.csv`: final physical metrics.
- `results.json`: completion and evaluation summary.
- `learning_curves.png` and `tracking_comparison.png`: exported figures.

TensorBoard is served at http://localhost:6008 while its local process is running.
Use `validation/ee_rmse_mm` and `validation/failures` to assess tracking;
`train/value_loss` is critic prediction loss, not position error. The full
repository test suite passed with 115 tests.
