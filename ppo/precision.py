"""PPO with smaller actor updates and independent fitting of its value network.

Only the current on-policy rollout is used. The clipped PPO policy loss, GAE,
reward, observations and command interface are unchanged. Actor KL stopping
does not stop value fitting. A single Adam optimizer retains SB3's standard
checkpoint format; only parameters with gradients are stepped in each phase.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance
import torch as th
from torch.nn import functional as F


@dataclass(frozen=True)
class LinearFloorSchedule:
    initial: float = 1e-4
    final: float = 3e-5

    def __post_init__(self):
        if not 0 < self.final <= self.initial or not np.isfinite(self.initial):
            raise ValueError("learning rates must be finite and 0 < final <= initial")

    def __call__(self, progress_remaining: float) -> float:
        return self.final + (self.initial - self.final) * float(np.clip(progress_remaining, 0, 1))


class PrecisionPPO(PPO):
    """Clipped PPO whose critic continues fitting after the actor's KL stop."""

    def __init__(self, *args, critic_learning_rate: float = 3e-4, **kwargs):
        if not np.isfinite(critic_learning_rate) or critic_learning_rate <= 0:
            raise ValueError("critic learning rate must be finite and positive")
        self.critic_learning_rate = critic_learning_rate
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        # Value-only steps must never change the actor through shared features.
        actor, critic = self.parameter_groups()
        actor_ids, critic_ids = {id(p) for p in actor}, {id(p) for p in critic}
        all_ids = {id(p) for p in self.policy.parameters() if p.requires_grad}
        if actor_ids & critic_ids or actor_ids | critic_ids != all_ids:
            raise ValueError("precision PPO requires separate MLP actor/critic heads and fixed features")

    def parameter_groups(self):
        actor = [*self.policy.mlp_extractor.policy_net.parameters(),
                 *self.policy.action_net.parameters(), self.policy.log_std]
        critic = [*self.policy.mlp_extractor.value_net.parameters(), *self.policy.value_net.parameters()]
        return actor, critic

    def _step_loss(self, loss, parameters, learning_rate):
        # Adam maintains a separate moment/step counter for each parameter.
        # grad=None keeps the other network and its Adam moments unchanged.
        for group in self.policy.optimizer.param_groups:
            group["lr"] = learning_rate
        self.policy.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = th.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
        self.policy.optimizer.step()
        return float(norm)

    def train(self):
        self.policy.set_training_mode(True)
        actor_lr = self.lr_schedule(self._current_progress_remaining)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_vf = self.clip_range_vf(self._current_progress_remaining) if self.clip_range_vf else None
        actor_parameters, critic_parameters = self.parameter_groups()
        actor_active = True
        actor_steps = critic_steps = 0
        policy_losses, value_losses, entropy_losses = [], [], []
        kls, clip_fractions, actor_norms, critic_norms = [], [], [], []
        last_actor_loss = 0.0
        for _epoch in range(self.n_epochs):
            for data in self.rollout_buffer.get(self.batch_size):
                if actor_active:
                    _, log_prob, entropy = self.policy.evaluate_actions(data.observations, data.actions)
                    advantages = data.advantages
                    if self.normalize_advantage and len(advantages) > 1:
                        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                    ratio = th.exp(log_prob - data.old_log_prob)
                    surrogate = th.minimum(advantages * ratio,
                                           advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range))
                    policy_loss = -surrogate.mean()
                    entropy_loss = -entropy.mean() if entropy is not None else log_prob.mean()
                    with th.no_grad():
                        log_ratio = log_prob - data.old_log_prob
                        kl = float(th.mean((th.exp(log_ratio) - 1) - log_ratio))
                    kls.append(kl)
                    clip_fractions.append(float(th.mean((th.abs(ratio - 1) > clip_range).float())))
                    if self.target_kl is not None and kl > 1.5 * self.target_kl:
                        actor_active = False
                        if self.verbose:
                            print(f"Actor KL stop at epoch {_epoch}: {kl:.5f}; critic continues", flush=True)
                    else:
                        actor_loss = policy_loss + self.ent_coef * entropy_loss
                        actor_norms.append(self._step_loss(actor_loss, actor_parameters, actor_lr))
                        last_actor_loss = float(actor_loss.detach())
                        actor_steps += 1
                        policy_losses.append(float(policy_loss.detach()))
                        entropy_losses.append(float(entropy_loss.detach()))

                # Recompute a separate graph after the actor step. This includes
                # every minibatch/epoch even when actor updates have stopped.
                values = self.policy.predict_values(data.observations).flatten()
                if clip_vf is not None:
                    values = data.old_values + th.clamp(values - data.old_values, -clip_vf, clip_vf)
                value_loss = F.mse_loss(data.returns, values)
                critic_norms.append(self._step_loss(self.vf_coef * value_loss, critic_parameters,
                                                    self.critic_learning_rate))
                value_losses.append(float(value_loss.detach()))
                critic_steps += 1
            self._n_updates += 1

        before = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        with th.no_grad():
            predictions, targets = [], []
            for data in self.rollout_buffer.get(self.batch_size):
                predictions.append(self.policy.predict_values(data.observations).flatten().cpu().numpy())
                targets.append(data.returns.cpu().numpy())
        predictions, targets = np.concatenate(predictions), np.concatenate(targets)
        after = explained_variance(predictions, targets)
        self.logger.record("train/learning_rate", actor_lr)
        self.logger.record("train/actor_learning_rate", actor_lr)
        self.logger.record("train/critic_learning_rate", self.critic_learning_rate)
        self.logger.record("train/policy_gradient_loss", np.mean(policy_losses))
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/loss", last_actor_loss + self.vf_coef * value_losses[-1])
        self.logger.record("train/approx_kl", np.mean(kls))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/clip_range", clip_range)
        self.logger.record("train/explained_variance", before)
        self.logger.record("train/value_explained_variance_after_update", after)
        self.logger.record("train/value_target_std", np.std(targets))
        self.logger.record("train/actor_gradient_steps", actor_steps)
        self.logger.record("train/critic_gradient_steps", critic_steps)
        self.logger.record("train/actor_kl_stopped", float(not actor_active))
        self.logger.record("train/actor_gradient_norm", np.mean(actor_norms))
        self.logger.record("train/critic_gradient_norm", np.mean(critic_norms))
        self.logger.record("train/std", float(th.exp(self.policy.log_std).mean().detach()))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
