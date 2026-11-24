# Loss and reward used by circle PPO

This describes the circle run in `results/ppo_circle_1m`: seed 0, eight
environments, 1000000 transitions, position cost and constraint penalty 1000.
There are two related quantities: the environment reward scores robot behavior;
PPO's actor-critic loss updates the policy and value networks from those rewards.

## Benchmark cost at 500 Hz

For simulation sample k:

\[
c_k=\|p_k-p_k^{ref}\|_2^2
    +10^{-9}\|\tau_k\|_2^2
    +10^{-6}\|\tau_k-\tau_{k-1}\|_2^2.
\]

| Term | Meaning |
|---|---|
| Position error | Squared TCP tracking error; actual and target positions are in metres. |
| Torque effort | Squared six-joint servo torque, excluding nominal gravity compensation, before total-torque clipping. Torque is in Nm. |
| Torque smoothness | Squared torque change between adjacent 2 ms samples, including changes across policy decisions. The first difference is zero. |

The general cost can also add `(L * orientation_error_angle)^2`, with angle in
radians. This run uses L=0, so orientation error is reported but unpenalized.

## Reward at 50 Hz

\[
r_t=-\frac{10000}{N}\sum_{k\in I_t}c_k
    -1000\,\nu_t\frac{\Delta t_t}{0.02}
    -\mathbf1_{failure}F(n,N).
\]

- N is the planned number of 500 Hz stream samples in the episode.
- I_t contains the samples executed in the current decision interval, normally ten.
- Delta t_t is the actual interval duration, normally 0.02 s; the final interval can be shorter.
- nu_t counts violated joint/constraint pairs, from zero to twelve.
- F is an additional terminal failure penalty.

The factor 10000 sets the base reward's numerical scale. Dividing by N makes
its episode contribution equal to the mean benchmark cost rather than a sum
that grows with episode duration. Constraint penalties accumulate with duration.
Without constraint penalties, a completed episode's raw return is `-10000 * J`,
where `J = mean(c_k)`. Reward normalization is disabled; observations are normalized.

## MPC command constraints

\[
\nu_t=\sum_{j=1}^{6}\left[
\mathbf1_{\{|u_{t,j}|>\pi+\epsilon_v\}}+
\mathbf1_{\{|50(u_{t,j}+\delta_{t,j}-\dot q_{t,j})|>40+\epsilon_a\}}
\right].
\]

The two constraints are commanded speed within +/-pi rad/s and nominal servo
acceleration demand within +/-40 rad/s^2. u is the requested full velocity
command, checked BEFORE actuator clipping. delta is the input-offset estimate
from measured velocity and command history, with observer gain 0.2; it is not a
hidden plant parameter or an extra actor observation. The policy command is
`u = qd_ref + 0.5 * clip(action, -1, 1)`.

Numerical margins accommodate OSQP solve residuals: epsilon_v=1e-5 rad/s and
epsilon_a=5e-4 rad/s^2. One violating joint/inequality costs -1000 for a full
decision interval; violating both on one joint costs -2000. Partial intervals
are weighted by duration. These are current-command checks; PPO does not
produce a planned sequence to constrain over MPC's future horizon. This penalty
method does not guarantee hard constraint satisfaction by the learned policy.

## Early failure

Failure occurs for invalid/nonfinite commands, states or costs, maximum
joint-reference error above 0.5 rad, or base stream cost at least 0.05.
With n samples observed at failure:

\[
F(n,N)=10000\left[0.05\frac{N-n}{N}+0.05\right]
       +12(1000)\frac{2N-n}{10}.
\]

The first part charges the worst accepted base cost for the missing samples
plus a whole-episode failure penalty. The second charges a worst-case whole
episode of constraint penalties plus the missing duration. Thus early failure
cannot avoid future negative rewards and improve the objective. A nonfinite or
over-limit failed sample contributes 0.05 to the finite training surrogate;
other observed samples retain their exact base cost. Failed benchmark episodes
separately score infinity.

## PPO neural-network loss

The optimizer minimizes:

\[
\mathcal L(\theta,\phi)=
-\mathbb E_t\left[\min\left(
\rho_t\widehat A_t,
\operatorname{clip}(\rho_t,0.8,1.2)\widehat A_t\right)\right]
+0.5\,\mathbb E_t[(V_\phi(o_t)-\widehat R_t)^2]
-0.0\,\mathbb E_t[\mathcal H(\pi_\theta(\cdot|o_t))].
\]

| Term | Purpose |
|---|---|
| Clipped policy loss | Favor actions with positive advantage and disfavor negative advantage. Clipping discourages overly large policy updates. |
| Value loss, coefficient 0.5 | Train the critic to predict the GAE return target. This is mean squared error, without value-function clipping. |
| Entropy bonus, coefficient 0 | No explicit entropy bonus in this run. Gaussian action sampling still provides exploration. |

\[
\rho_t=\frac{\pi_\theta(a_t|o_t)}{\pi_{old}(a_t|o_t)}.
\]

o_t is the normalized 90-value observation, a_t the sampled Gaussian action,
theta the actor parameters and phi the critic parameters. The likelihood ratio
compares the current policy with the policy that collected the rollout.
Advantages are standardized within each minibatch for the policy loss.

Advantages use GAE with gamma=1 and lambda=0.95:

\[
d_t=r_t+\gamma V_{old}(o_{t+1})-V_{old}(o_t),\qquad
A_t^{GAE}=\sum_{\ell\ge0}(\gamma\lambda)^\ell d_{t+\ell},\qquad
\widehat R_t=A_t^{GAE}+V_{old}(o_t).
\]

The critic target uses the advantages BEFORE minibatch standardization.
Terminal states do not bootstrap future value; unfinished rollout-buffer cuts
do. Each actor/critic has two 256-unit hidden layers. Adam uses learning rate
3e-4, up to ten epochs per rollout, batch size 1000 and gradient norm limit 0.5.
The KL target is 0.02; SB3 stops an update early if approximate KL exceeds 1.5
times that target. There is no additional KL term in the loss above.

## Reading TensorBoard

`benchmark/episode_cost_completed` is the base physical benchmark cost;
`benchmark/ppo_episode_cost` includes the finite failure and constraint
penalties. `rollout/ep_rew_mean` is mean raw episode return.
`train/value_loss` is mean squared return-prediction error, which can be very
large because failure returns reach millions. It is not TCP tracking error.
`train/loss` is the combined loss from the last minibatch, while policy/value
loss curves are averages over the minibatches processed during the update.

Implementations: `ur7e_bench/metrics.py`, `ur7e_bench/constraints.py`,
`ur7e_bench/rl_env.py`, `scripts/train_ppo.py`, and the installed SB3 PPO class.

## View the trained checkpoint

From PowerShell in the repository:

```powershell
wsl -d Ubuntu -- bash /mnt/c/Users/marco/CODE/eecs106a-fa26-final-project/scripts/view_ppo_wsl.sh
Start-Process http://localhost:8766
```

This loads the selected checkpoint and its paired observation normalization
statistics, runs deterministic actions through `UREnv.run`, then loops the
recorded episode in the MuJoCo Studio browser viewer. Cyan marks the reference;
red marks the actual TCP path. The default is held-out plant 0 at circle speed 1.
Use `--scenario nominal`, `--scenario ood` (+2 kg payload), `--plant-index 1`,
or `--speed 0.5` to change the evaluation. The server binds to loopback only.
Close the server with Ctrl+C.

The 1000000-step checkpoint completes this default episode without failure or
constraint violations, with position RMS error 134.75 mm and peak error
169.66 mm. Its tracking remains weak. Exported rollout arrays and metrics are
saved locally under `results/ppo_circle_1m/preview/`; the viewer is a replay,
not a continuing training run.
