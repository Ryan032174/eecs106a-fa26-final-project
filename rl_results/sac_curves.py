"""Plot the published figure-eight SAC model's training and validation histories."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from .benchmark import ROOT, read, relative, sha, write

MODEL = ROOT / "trained_models/sac/figure8_position_shaped/figure8_position_seed0"
LOG = ROOT / "sac/logs/reward_comparison_1m_seed0/figure8_position_shaped_1m_seed0/figure8_position_sac_seed0_log/progress.csv"
TRAIN_FIELDS = {"episode_return": "rollout/ep_rew_mean", "actor_loss": "train/actor_loss",
                "critic_loss": "train/critic_loss", "entropy_coefficient": "train/ent_coef"}


def export_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(out, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    manifest_path = MODEL / "sac_seed0_manifest.json"
    manifest = read(manifest_path)
    pair = read(MODEL / "sac_seed0_checkpoint.json")
    for name, key in (("sac_seed0.zip", "policy_sha256"), ("sac_seed0_vecnorm.pkl", "vecnorm_sha256")):
        if sha(MODEL / name) != pair[key]:
            raise ValueError(f"published checkpoint mismatch: {name}")
    validation = [item["validation"] for item in manifest["checkpoints"]]
    selected = pair["timesteps"]
    out.mkdir(parents=True, exist_ok=True)
    training_path = out / "sac_figure8_training.csv"
    if log.exists():
        with log.open(newline="", encoding="utf-8") as handle:
            raw = list(csv.DictReader(handle))
        # Match all validation records to the published manifest, tying this local log to that run.
        logged_validation = [r for r in raw if r.get("validation/episodes")]
        if len(logged_validation) != len(validation):
            raise ValueError("training log and published validation history differ in length")
        for row, item in zip(logged_validation, validation):
            for key in ("failures", "ee_rmse_mm", "ppo_episode_cost", "wall_s"):
                if not math.isclose(float(row[f"validation/{key}"]), item[key], rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"training log does not match the published checkpoint: {key}")
        training = [dict(transitions=int(float(r["time/total_timesteps"])),
                         **{key: float(r[field]) if r.get(field) else None for key, field in TRAIN_FIELDS.items()})
                    for r in raw if r.get("time/total_timesteps")]
        export_csv(training_path, training)
    elif training_path.exists():
        with training_path.open(newline="", encoding="utf-8") as handle:
            training = [{k: float(v) if v else None for k, v in row.items()} for row in csv.DictReader(handle)]
    else:
        training = []

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 170, "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, (key, title, ylabel) in zip(axes[0], (("episode_return", "Training episode return", "SB3 ep_rew_mean (higher is better)"),
                                               ("actor_loss", "Actor loss", "Logged loss"),
                                               ("critic_loss", "Critic loss", "Logged loss"))):
        points = [r for r in training if r[key] is not None]
        if points:
            ax.plot([r["transitions"] / 1e6 for r in points], [r[key] for r in points], color="#c97819", linewidth=1.1)
        else:
            ax.text(0.5, 0.5, "Training log unavailable", ha="center", transform=ax.transAxes)
        ax.set(title=title, ylabel=ylabel)

    x = np.array([v["transitions"] for v in validation]) / 1e6
    failed = np.array([v["failures"] > 0 for v in validation])
    y = np.array([v["ee_rmse_mm"] for v in validation])
    axes[1, 0].plot(x, y, color="#a7a7a7", linestyle="--", linewidth=1)
    axes[1, 0].scatter(x[failed], y[failed], color="#c34646", marker="x", s=45, label="Includes failed episode prefixes")
    axes[1, 0].scatter(x[~failed], y[~failed], color="#168a66", s=45, label="All 6 episodes completed")
    axes[1, 0].scatter(selected / 1e6, manifest["best"]["ee_rmse_mm"], color="#111111", marker="*", s=130, label="Published checkpoint", zorder=5)
    axes[1, 0].set(title="Validation tracking error", ylabel="Logged TCP RMSE [mm]")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(x, [v["ppo_episode_cost"] for v in validation], "o-", color="#6c62a5", markersize=4)
    axes[1, 1].set(title="Shared validation objective", ylabel="Failure-aware cost (lower is better)", yscale="log")
    axes[1, 2].bar(x, [v["failures"] for v in validation], width=0.06, color="#c34646")
    axes[1, 2].set(title="Validation failures", ylabel="Failed episodes / 6", ylim=(0, 6.5), yticks=range(7))
    for ax in axes.ravel():
        ax.axvline(selected / 1e6, color="#222222", linestyle=":", linewidth=1.3)
        ax.set(xlim=(-0.02, 1.02), xticks=np.arange(0, 1.01, 0.2), xlabel="Training transitions [millions]")
        ax.grid(alpha=0.2)
    fig.suptitle("Published SAC | figure eight | shaped reward | seed 0\n"
                 "1M transitions completed; selected checkpoint = 400k (dotted line)", fontsize=15)
    fig.savefig(out / "sac_figure8_training_curves.png")
    plt.close(fig)
    export_csv(out / "sac_figure8_validation.csv", [{k: v.get(k) for k in
               ("transitions", "failures", "episodes", "ee_rmse_mm", "ori_rms_deg", "ppo_episode_cost",
                "speed_constraint_count", "acceleration_constraint_count", "wall_s")} for v in validation])
    write(out / "sac_figure8_curves_provenance.json",
          dict(model_directory=relative(MODEL), selected_transitions=selected,
               policy_sha256=pair["policy_sha256"], normalization_sha256=pair["vecnorm_sha256"],
               manifest_sha256=sha(manifest_path), training_source=relative(log),
               training_log_sha256=sha(log) if log.exists() else None,
               training_export_sha256=sha(training_path) if training_path.exists() else None,
               validation_records=len(validation), training_records=len(training),
               note="Validation history is shipped with the model. Training logs are from the matching local run; "
                    "every saved validation record was checked against the published manifest. "
                    "Failed-episode TCP errors describe incomplete prefixes and are diagnostic only."))
    print(f"Saved {out / 'sac_figure8_training_curves.png'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=LOG)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/rl_summary")
    args = parser.parse_args()
    plot(args.out_dir, args.log)


if __name__ == "__main__":
    main()
