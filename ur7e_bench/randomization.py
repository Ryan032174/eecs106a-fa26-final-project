"""Single source of truth for domain randomization (DR).

Both the RL environment (rl_env.URTrackingEnv) and the classical tuner
(scripts/tune.py --dr) draw training conditions from HERE, so "same training
distribution for every controller" holds by construction. Change ranges here
only, and re-tune / re-train everything afterwards.

The out-of-distribution test (+2 kg payload) is deliberately outside
PAYLOAD_RANGE_KG.
"""
from __future__ import annotations

import numpy as np

from .model import GRIPPER_MASS_KG, PlantParams

TRAIN_SPEEDS = (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)
GRIPPER_SCALE = (0.8, 1.2)
PAYLOAD_RANGE_KG = (0.0, 1.5)
FRICTION_SCALE = (0.5, 1.5)
OOD_PAYLOAD_KG = 2.0


def sample_plant(rng: np.random.Generator) -> PlantParams:
    base = PlantParams()
    return PlantParams(
        gripper_mass_kg=GRIPPER_MASS_KG * rng.uniform(*GRIPPER_SCALE),
        extra_payload_kg=float(rng.uniform(*PAYLOAD_RANGE_KG)),
        viscous=base.viscous * rng.uniform(*FRICTION_SCALE, 6),
        coulomb=base.coulomb * rng.uniform(*FRICTION_SCALE, 6),
    )


def sample_speed(rng: np.random.Generator) -> float:
    return float(rng.choice(TRAIN_SPEEDS))


def training_conditions(n: int, seed: int):
    """n seeded (plant, speed) draws from the training distribution."""
    rng = np.random.default_rng(seed)
    return [(sample_plant(rng), sample_speed(rng)) for _ in range(n)]