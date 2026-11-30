"""PPO-only evaluation metadata and a single matched-budget 1 mm pilot."""
import pytest

from ppo.figure8_reward_study import command_for_pilot
from ppo.score_reward_variant import evaluation_descriptor
from ppo.train_reward_variant import parse_args
from ur7e_bench.metrics import COST_PROTOCOL


def test_new_pilot_is_one_seed_one_million_steps_and_standard_ppo():
    command = command_for_pilot()
    args = parse_args(command[3:])
    assert command[2] == "ppo/train_reward_variant.py"
    assert args.reward == "tracking_1mm_bonus" and args.task == "figure8" and args.cost == "position"
    assert args.seed == 0 and args.seeds is None and args.steps == 1_000_000
    assert args.envs * args.rollout_steps == 4000 and args.steps % 4000 == 0
    assert args.ppo_profile == "standard" and args.interface == "v1" and args.residual_base is None


def test_descriptor_uses_actual_checkpoint_protocol_without_relabelling_legacy_gains():
    pair = dict(policy_sha256="policy", vecnorm_sha256="stats", config=dict(cost_protocol=COST_PROTOCOL,
                task="figure8", cost="position", mode="velocity", constraint_penalty_weight=1000., residual_base=None))
    descriptor = evaluation_descriptor(pair)
    assert descriptor["controllers"] == {}
    assert descriptor["cost_protocol"] == COST_PROTOCOL and descriptor["constraint_penalty_weight"] == 1000
    assert descriptor["task"] == "figure8" and descriptor["cost"] == "position"
    pair["config"]["cost_protocol"] = "old"
    with pytest.raises(ValueError):
        evaluation_descriptor(pair)
