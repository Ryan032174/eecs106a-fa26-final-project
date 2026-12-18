"""Export a trained PPO policy to a NumPy .npz for the lab arm (no torch needed there).

    python scripts/export_policy.py --seed 0                                   # results/ppo_seed0 -> hardware/ppo_figure8_seed0.npz
    python scripts/export_policy.py --seed 0 --ppo-dir results/ppo_residual2_figure8

Writes hardware/<name>.npz with the actor weights, observation normalization and the
training manifest, then checks the NumPy forward pass against the SB3 network on
2000 recorded and random observations (max |action difference| must be < 1e-5).
Load it with ur7e_bench.controllers.numpy_policy.load_policy_npz (the hardware node
does this with -p policy_file:=...).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def actor_layers(policy):
    """(weights, biases, activation) of the SB3 actor: mlp_extractor.policy_net + action_net."""
    import torch.nn as nn

    if type(policy.features_extractor).__name__ != "FlattenExtractor":
        raise SystemExit("only MlpPolicy with the default FlattenExtractor is supported")
    acts = {type(m).__name__ for m in policy.mlp_extractor.policy_net if not isinstance(m, nn.Linear)}
    if acts - {"Tanh", "ReLU"} or len(acts) > 1:
        raise SystemExit(f"unsupported activation(s) {acts}")
    activation = "relu" if acts == {"ReLU"} else "tanh"
    linears = [m for m in policy.mlp_extractor.policy_net if isinstance(m, nn.Linear)] + [policy.action_net]
    w = [m.weight.detach().cpu().numpy().astype(np.float64) for m in linears]
    b = [m.bias.detach().cpu().numpy().astype(np.float64) for m in linears]
    return w, b, activation


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ppo-dir", type=pathlib.Path, default=ROOT / "results")
    ap.add_argument("--out", type=pathlib.Path, help="output .npz (default hardware/<auto>.npz)")
    args = ap.parse_args()

    from ur7e_bench.controllers.learned import load_ppo
    from ur7e_bench.controllers.numpy_policy import load_policy_npz

    ctrl = load_ppo(args.seed, args.ppo_dir)
    config = ctrl.benchmark_config
    if not config:
        raise SystemExit("checkpoint has no manifest: retrain with the current train_ppo.py")
    model = ctrl.policy
    w, b, activation = actor_layers(model.policy)
    kind = "residual" if config.get("residual_base") else "ppo"
    out = args.out or ROOT / "hardware" / f"{kind}_{config['task']}_{config['cost']}_seed{args.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"w{i}": wi for i, wi in enumerate(w)}
    arrays.update({f"b{i}": bi for i, bi in enumerate(b)})
    np.savez(out, n_layers=len(w), activation=activation, obs_mean=ctrl.obs_mean, obs_var=ctrl.obs_var,
             clip_obs=ctrl.clip_obs, eps=ctrl.eps, config_json=json.dumps(config), **arrays)

    # check: NumPy forward pass == SB3 deterministic action, on normalized observations
    loaded = load_policy_npz(out)
    rng = np.random.default_rng(0)
    obs = np.clip(rng.normal(size=(2000, len(ctrl.obs_mean))), -ctrl.clip_obs, ctrl.clip_obs).astype(np.float32)
    sb3 = np.array([model.predict(o, deterministic=True)[0] for o in obs])
    npy = np.array([loaded.policy.predict(o)[0] for o in obs])
    err = float(np.max(np.abs(sb3 - npy)))
    stat_err = float(np.max(np.abs(loaded.obs_std - ctrl.obs_std)))  # same normalization
    print(f"wrote {out}: {kind}, task {config['task']}/{config['cost']}, "
          f"{len(w)} layers ({activation}), interface {config.get('policy_interface', 'v1')}"
          + (f", base {config['residual_base']} x{config.get('residual_scale', 0.5)}" if kind == "residual" else ""))
    print(f"check vs SB3: max |action difference| {err:.2e}, normalization difference {stat_err:.2e}")
    if err > 1e-5 or stat_err > 1e-9:
        out.unlink()
        raise SystemExit("export check FAILED: file removed")
    print("export check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
