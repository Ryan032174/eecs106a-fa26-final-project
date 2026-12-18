"""Versioned definitions and mathematical signal checks for all three PPO rewards."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ur7e_bench.tracking_reward import MULTISCALE_TRACKING_PROFILE
from ur7e_bench.tracking_1mm_bonus import PROFILE, reward_parameters


def reward_catalog():
    return dict(schema_version=1, baseline_default_unchanged=True,
                scoring="Exact shared ppo_episode_cost; failures first; raw returns are not comparable",
                rewards=[dict(name="baseline", cli_reward="shaped", profile="shaped",
                              formula="max(-1000 * mean_shared_stream_cost, -50) - violation_count",
                              failure="additional -50 * (remaining_decisions + 1)",
                              geometry="shared position/pose cost", regularization="inside shared stream cost",
                              maximum_successful_step_reward=0., duration="per-decision mean cost"),
                         dict(name="tracking", cli_reward="tracking_shared_cost", profile=MULTISCALE_TRACKING_PROFILE,
                              formula="(exp(-c/0.02^2) + 0.5*exp(-c/0.003^2))*exp(-0.1*violations)*dt/0.02",
                              c="mean shared stream cost, including geometry, effort and torque changes",
                              failure_reward=-5., maximum_successful_step_reward=1.5,
                              raw_joint_reference_bonus=False),
                         dict(name="tracking_1mm_bonus", cli_reward="tracking_1mm_bonus", profile=PROFILE,
                              formula="(0.75*exp(-g/0.02^2)+0.5*exp(-g/0.003^2)+0.25*exp(-g/0.001^2))*exp(-(effort+smoothness)/0.01^2-0.1*violations)*dt/0.02",
                              g="mean geometric stream cost: squared TCP error plus pose orientation if requested",
                              effort="mean 1e-9 * squared logged torque norm",
                              smoothness="mean 1e-6 * squared adjacent logged torque change",
                              parameters=reward_parameters(), entry_point="ppo/train_reward_variant.py")])


def save_catalog(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward_definitions.json").write_text(json.dumps(reward_catalog(), indent=2) + "\n", encoding="utf-8")


def plot_signals(out):
    import csv
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ur7e_bench.tracking_reward import multiscale_tracking_reward
    from ur7e_bench.tracking_1mm_bonus import tracking_1mm_components
    out = Path(out)
    save_catalog(out)
    errors = np.linspace(0, 30, 601)
    rows = []
    for error in errors:
        g = (error / 1000)**2
        new = tracking_1mm_components(g, 0., 0., .02)
        rows.append(dict(error_mm=float(error), baseline=-min(1000*g, 50),
                         tracking=multiscale_tracking_reward(g, .02),
                         tracking_1mm_bonus=new["total"], bonus_20mm=new["bonus_20mm"],
                         bonus_3mm=new["bonus_3mm"], bonus_1mm=new["bonus_1mm"]))
    with (out / "reward_signal_grid.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    def at(error):
        return next(row for row in rows if np.isclose(row["error_mm"], error))
    old_gain = at(.5)["tracking"] - at(1.)["tracking"]
    new_gain = at(.5)["tracking_1mm_bonus"] - at(1.)["tracking_1mm_bonus"]
    regulated = tracking_1mm_components(1e-6, 0., 1e-6, .02)
    (out / "reward_balance_checks.json").write_text(json.dumps(dict(
        interpretation="Mathematical reward checks, not measured policy performance",
        maximum_successful_reward=1.5, failure_reward=-5.,
        old_reward_gain_from_1mm_to_half_mm=old_gain, new_reward_gain_from_1mm_to_half_mm=new_gain,
        precision_gain_ratio=new_gain / old_gain,
        regularization_multiplier_at_1e_minus_6_cost=regulated["regularization_multiplier"],
        bonus_maxima=dict(broad=.75, mid=.5, fine=.25)), indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for name in ("tracking", "tracking_1mm_bonus"):
        y = np.array([r[name] for r in rows])
        axes[0].plot(errors, y, label=name)
        axes[1].plot(errors, y[0] - y, label=name)
    axes[0].set(xlabel="Geometric RMS error (mm)", ylabel="raw reward / 20 ms", title="Acquisition and tracking")
    axes[1].set(xlabel="Geometric RMS error (mm)", ylabel="reward loss from perfect tracking", xlim=(0, 3), title="Precision incentive")
    for key in ("bonus_20mm", "bonus_3mm", "bonus_1mm"):
        axes[2].plot(errors, [r[key] for r in rows], label=key)
    axes[2].set(xlabel="Geometric RMS error (mm)", ylabel="raw bonus / 20 ms", xlim=(0, 5), title="New reward components")
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle("Reward functions only: zero regularization and violations; not training results")
    fig.savefig(out / "reward_signals.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "reports/figure8_reward_comparison")
    plot_signals(parser.parse_args().out_dir)
