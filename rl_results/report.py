"""Build the RL results document and figures from measured benchmark episodes."""
from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import ROOT, read


def fmt(value, digits=3):
    return "FAIL" if value is None else f"{value:.{digits}f}"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                       *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def sac_details(cases, summary):
    """Distinguish selected SAC weights, complete training budgets and held-out results."""
    rows = []
    for case in cases:
        if case["family"] != "SAC":
            continue
        manifest = read(ROOT / case["directory"] / "sac_seed0_manifest.json")
        budget = manifest["budget"]
        seconds = round(budget["wall_s"])
        runtime = f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m {seconds % 60:02d}s"
        scores = {(s["scenario"], s["speed"]): s for s in summary if s["case_id"] == case["id"]}
        violations = sum(s["acceleration_violations"] for s in scores.values())
        rows.append([f"{case['task']} / {case['config'].get('reward_mode', case['config'].get('reward_profile'))}",
                     f"{case['selected_transitions']:,}",
                     f"{case['config']['device']} / {case['config']['envs']} / {case['config']['torch_threads']}", runtime,
                     *(fmt(scores[("heldout", speed)]["ee_rmse_mm"]) for speed in (0.25, 0.5, 0.75, 1.0)),
                     fmt(scores[("payload_2kg", 1.0)]["ee_rmse_mm"]),
                     f"{sum(s['failures'] for s in scores.values())}/20", str(violations)])
    return ["## Published SAC models: performance and training audit", "",
            "Both published pairs were fetched/verified on `origin/RL-models` and evaluated above. "
            "Each completed 1M training transitions. Execution settings below come from its saved configuration "
            "(figure8 used one environment; the older circle run used four). "
            "The following TCP RMSE values are measured with the pinned integration harness, "
            "averaged across four held-out plants; OOD is one +2 kg plant.", "",
            table(["Model", "Selected step", "Device / envs / Torch threads", "Training + validation wall time", "0.25x [mm]", "0.5x [mm]",
                   "0.75x [mm]", "1x [mm]", "OOD 1x [mm]", "Failures", "Accel violations / 20 episodes"], rows), "",
            "Figure8's 400k checkpoint was selected after about 2h 22m; the full run took about 5h 21m "
            "(5h 20m training plus 57 s validation). Its saved validation bank has 0/6 failures at 400k, "
            "57.409 mm TCP RMSE, and shared objective 366.636. At 1M, 1/6 validation episodes failed; "
            "the logged 49.059 mm error includes an incomplete prefix and is not a successful full-episode score. "
            "Validation-bank values and held-out benchmark values measure different conditions.", "",
            "The run used the full SAC update budget: 995,000 gradient updates after 5,000 warmup transitions. "
            "Its mean end-to-end throughput was about 52 transitions/s. A separate short CPU timing pilot measured "
            "37.8 transitions/s for standard SAC and 77.0 for `fast`; `fast` uses one quarter as many updates. "
            "That pilot had other training active, excluded validation/checkpoint overhead, and did not establish "
            "retained accuracy. GPU throughput was not measured. "
            "[Timing evidence](../../sac/reports/throughput/benchmark.json).", "",
            "The circle pair uses the older experimental tracking-v3 interface and is diagnostic. "
            "Integration's separate tracking-reward SAC figure8/wrist results remain archived context: "
            "their evaluated seeds and policy hashes are recorded, but those model binaries were not found "
            "in the fetched branches, pull-request heads or Git history. They must not replace the published "
            "shaped-model values by name alone.", ""]


def plots(out, inventory, summary, demo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from .view import load_demo
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.dpi": 170})
    colors = {"PPO": "#397bcc", "SAC": "#d77b23", "Residual PPO": "#149d71",
              "Residual SAC": "#9b57b3", "Classical": "#555566"}
    cases = inventory["cases"]
    lookup = {(s["case_id"], s["scenario"], s["speed"]): s for s in summary}
    speeds = inventory["protocol"]["speeds"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for i, task in enumerate(("figure8", "wrist")):
        chosen = [c for c in cases if c["task"] == task and
                  (c["kind"] == "policy" or c["label"] in ("MPC (feasible ref)", "PID+ModelFF (feasible ref)", "NMPC"))]
        for j, scenario in enumerate(("heldout", "payload_2kg")):
            ax = axes[i, j]
            for index, case in enumerate(chosen):
                values = [lookup[(case["id"], scenario, s)] for s in speeds]
                linestyle = ("-", "--", ":", "-.")[index % 4]
                ax.plot(speeds, [s["ee_rmse_mm"] for s in values], linestyle=linestyle, marker="o",
                        color=colors[case["family"]], label=case["label"], linewidth=1.6, markersize=3)
                failed_speeds = [s["speed"] for s in values if s["failures"]]
                if failed_speeds:
                    ax.plot(failed_speeds, [0.97] * len(failed_speeds), "x", color=colors[case["family"]],
                            transform=ax.get_xaxis_transform(), clip_on=False)
            ax.set(yscale="log", xticks=speeds, xlabel="Reference speed multiplier", ylabel="TCP position RMSE [mm]",
                   title=f"{'Figure eight / position' if task == 'figure8' else 'Near-singular wrist / pose'} — "
                         f"{'4 held-out plants' if scenario == 'heldout' else '+2 kg OOD payload'}")
            ax.grid(alpha=0.2, which="both")
            ax.legend(fontsize=7, loc="best")
    fig.suptitle("Frozen policies evaluated with integration's shared benchmark (seed 0)\n"
                 "Mean episode RMSE; gaps and top × markers indicate failed groups", fontsize=13)
    fig.savefig(out / "tracking_vs_speed.png")
    plt.close(fig)

    selected = [c for c in cases if c["kind"] == "policy" and not c["experimental"]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.4), constrained_layout=True)
    labels = [f"{c['task']} | {c['label']}" for c in selected]
    for index, (metric, title) in enumerate((("ori_rms_deg", "Orientation RMS [deg] at 1x (held-out)"),
                                            ("ppo_episode_cost", "Shared objective at 1x (held-out)"),
                                            ("failures", "Failed episodes / 20 (all speeds / plants)"))):
        values = []
        for c in selected:
            values.append(sum(s["failures"] for s in summary if s["case_id"] == c["id"]) if metric == "failures"
                          else lookup[(c["id"], "heldout", 1.0)][metric])
        axes[index].barh(range(len(selected)), [np.nan if v is None else v for v in values],
                         color=[colors[c["family"]] for c in selected])
        axes[index].set_yticks(range(len(selected)), labels if index == 0 else [])
        axes[index].invert_yaxis()
        axes[index].set_title(title, fontsize=10)
        if metric != "failures":
            axes[index].set_xscale("log")
        axes[index].grid(axis="x", alpha=0.2)
        for k, value in enumerate(values):
            if value is None:
                axes[index].text(0.05, k, "FAIL", transform=axes[index].get_yaxis_transform(), color="#b33")
    fig.savefig(out / "orientation_objective_failures.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    for ax, task in zip(axes, ("figure8", "wrist")):
        for index, c in enumerate(c for c in selected if c["task"] == task):
            stem = "sac_seed0" if c["family"] in ("SAC", "Residual SAC") else "ppo_seed0"
            manifest = read(ROOT / c["directory"] / f"{stem}_manifest.json")
            validation = [item["validation"] for item in manifest["checkpoints"]]
            x = [v["transitions"] / 1e6 for v in validation]
            y = [v["ee_rmse_mm"] if v["failures"] == 0 else np.nan for v in validation]
            ax.plot(x, y, color=colors[c["family"]], linestyle=("-", "--", ":", "-.")[index % 4], label=c["label"])
            best = c["validation"]
            ax.scatter(c["selected_transitions"] / 1e6, best["ee_rmse_mm"], marker="*", s=65,
                       color=colors[c["family"]], zorder=4)
        ax.set(title=task, xlabel="Training transitions [millions]", ylabel="Saved validation TCP RMSE [mm]", yscale="log")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2, which="both")
    fig.suptitle("Training validation histories — stars mark saved selected checkpoints; failed evaluations omitted")
    fig.savefig(out / "learning_curves.png")
    plt.close(fig)

    _, rollouts = load_demo(out / "demo.json")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for entry, r in zip(demo["models"], rollouts):
        color = colors[entry["label"]]
        axes[0].plot(r["tcp"][:, 0] * 1000, r["tcp"][:, 2] * 1000, label=entry["label"], color=color)
        axes[1].plot(r["t"], np.linalg.norm(r["tcp"] - r["tcp_ref"], axis=1) * 1000, color=color, label=entry["label"])
        axes[2].plot(r["t"], r["q"][:, 2], color=color, label=entry["label"])
    r = rollouts[0]
    axes[0].plot(r["tcp_ref"][:, 0] * 1000, r["tcp_ref"][:, 2] * 1000, "k--", label="Reference", linewidth=1)
    axes[0].set(xlabel="Base-frame X [mm]", ylabel="Base-frame Z [mm]", title="Figure eight: actual TCP paths", aspect="equal")
    axes[1].set(xlabel="Simulation time [s]", ylabel="TCP position error [mm]", title="Instantaneous error", yscale="log")
    axes[2].plot(r["t"], r["q_ref"][:, 2], "k--", label="Reference")
    axes[2].set(xlabel="Simulation time [s]", ylabel="Elbow joint angle [rad]", title="Joint position and seconds")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(out / "figure8_demo_traces.png")
    plt.close(fig)


def document(out, inventory, summary, demo):
    cases, protocol = inventory["cases"], inventory["protocol"]
    lookup = {(s["case_id"], s["scenario"], s["speed"]): s for s in summary}
    link = f"https://github.com/Ryan032174/eecs106a-fa26-final-project/blob/{protocol['benchmark_commit']}"
    verification = read(out / "verification.json") if (out / "verification.json").exists() else {}
    verification_note = (
        f"Validation: {verification.get('targeted_tests', {}).get('passed', 'unrecorded')} targeted tests passed. "
        f"An independent run of integration's official `scripts/evaluate_velocity.py` reproduced "
        f"{verification.get('episodes')} selected-PPO episodes for TCP/orientation errors, shared costs, "
        "constraint counts and completion (wall-clock timings excluded). "
        "See [verification.json](verification.json) for maximum differences and recorded viewer checks."
        if verification.get("status") == "passed" else "Independent evaluator cross-check: to do.")
    lines = ["# RL models: measured results and remaining experiments", "",
             "Fresh evaluation of the available saved models, using integration's simulator, references, "
             "controller factory, costs and failure guards. This evaluates frozen policies; it does not retrain them.", "",
             f"Benchmark commit: [`{protocol['benchmark_commit'][:12]}`]"
             f"(https://github.com/Ryan032174/eecs106a-fa26-final-project/commit/{protocol['benchmark_commit']}). "
             f"**{20 * len(cases)} episodes, {len(cases)} controller/model configurations, training/tuning seed 0.** "
             "Every configuration has 16 held-out episodes and 4 payload-OOD episodes.", "",
             "## Protocol and interpretation", "",
             "- Velocity interface, 1 kHz physics and 500 Hz command stream; 50 Hz learned actors. "
             "Residual PPO holds its learned correction for 20 ms while its embedded PID+ModelFF base and final limiter update at 500 Hz. "
             "Classical controllers retain their tuned decision rates; rates are in episodes.csv.",
             "- Evaluation speeds: 0.25, 0.5, 0.75 and 1.0. Four plants drawn with reserved RNG seed 9999, "
             "plus one otherwise-default plant with an unmodeled +2 kg payload. Joint noise: 1.5e-5 rad; "
             "noise seed equals plant index. This reproduces the frozen benchmark's noise convention, including its "
             "reuse of tuning-condition noise seeds; independent noise repetitions remain to do.",
             "- TCP position uses L2 RMSE in millimeters. Pose cost additionally uses orientation angle with a 0.1 m lever arm. "
             "The shared stream cost adds weighted effort and torque-change terms (1e-9 and 1e-6). "
             "The shared augmented objective adds raw-command speed/acceleration penalties with weight 1000. "
             "It is not the training reward for tracking-reward models.",
             "- Tables average each episode's RMSE across plants. Any failed episode makes that group's RMSE **FAIL**; "
             "partial failed trajectories never receive a successful headline score. CSV preserves failure reason, "
             "completion, transient/steady errors, peak errors, constraint counts, effort, saturation and compute time. "
             "Counts are monitored joint/decision violations before command clipping, not physical collisions.",
             "- Policy and normalization checksums are verified. Integration's actual source files are hashed in inventory.json. "
             "Frozen policies were trained with earlier source versions; this is a fresh evaluation under the pinned newer harness. "
             "Policy inference is deterministic on CPU. Compute timings describe this machine and include controller decisions, "
             "not a verified hardware real-time budget. This was a shared workstation session including visualization; "
             "isolated controller profiling remains necessary for timing claims.",
             "- Seed 0 gives a checkpoint comparison, not an algorithm-wide statistical claim. "
             "Different rewards, action authority (plain policies ±0.5 rad/s around feedforward versus residual ±0.05 rad/s), "
             "base knowledge and rates are material differences. Position-only figure8 training does not optimize orientation.", "",
             "## Model inventory and training budgets", "",
             "Selected step and training budget differ: current-interface checkpoints were selected by saved validation "
             "failures and then the shared objective. Legacy circle checkpoints instead use failures and then squared TCP RMSE. "
             "These held-out results were not used for selection. Original checkpoint/normalization pairs remain intact. "
             "The public residual figure8 200k snapshot is superseded here by its completed local 1M run.", ""]
    def score(identifier, scenario="heldout"):
        return lookup[(identifier, scenario, 1.0)]["ee_rmse_mm"]

    f8 = {family: next(c for c in cases if c["id"] == identifier)
          for family, identifier in zip(("PPO", "SAC", "Residual PPO"), protocol["demo_ids"])}
    wrist_ppo = next(c for c in cases if c["id"] == "wrist_pose__ppo__tracking")
    wrist_res = next(c for c in cases if c["id"] == "wrist_pose__residual_ppo__shaped")
    wrist_mpc = next(c for c in cases if c["task"] == "wrist" and c["label"] == "MPC (feasible ref)")
    highlights = ["## Main findings", "",
                  f"- **Figure eight, full speed:** residual PPO (shaped) {fmt(score(f8['Residual PPO']['id']))} mm, "
                  f"PPO with the 1 mm bonus {fmt(score(f8['PPO']['id']))} mm, and the available shaped SAC "
                  f"{fmt(score(f8['SAC']['id']))} mm, averaged across four held-out plants. "
                  "This compares the available selected checkpoints and their different training rewards.",
                  f"- **Near-singular wrist, full speed:** tracking PPO {fmt(score(wrist_ppo['id']))} mm, "
                  f"shaped residual PPO {fmt(score(wrist_res['id']))} mm, and feasible-reference MPC "
                  f"{fmt(score(wrist_mpc['id']))} mm. Position error alone misses orientation and raw-command "
                  "constraint penalties; inspect those alongside completion.",
                  "- **Reward choice matters:** compare shaped, tracking and 1 mm-bonus PPO rows under the same evaluator. "
                  "A completed training budget does not imply accurate tracking or constraint-free commands. "
                  "The SAC result here does not establish the quality of a separately trained tracking SAC policy.",
                  "- **Residual learning needs a base ablation:** the paired table below shows the measured improvement "
                  "or regression relative to the exact embedded controller. Much of residual PPO's accuracy may come "
                  "from that controller; the comparison does not attribute the whole result to learning.",
                  "- **Generalization evidence is limited:** held-out dynamics, intermediate speeds and payload extrapolation "
                  "are covered here. Training-seed uncertainty, unseen-path transfer and hardware accuracy remain open.", ""]
    lines[6:6] = highlights
    policies = [c for c in cases if c["kind"] == "policy"]
    lines += [table(["Task/cost", "Model / reward", "Run status", "Recorded / requested", "Selected step", "Published pair"],
                    [[f"{c['task']}/{c['cost']}", c["label"] + (" (legacy diagnostic)" if c["experimental"] else ""),
                      c["training_status"], f"{c['recorded_transitions']:,} / {c['requested_transitions']:,}",
                      f"{c['selected_transitions']:,}", "yes" if c["published"] else "local completed run"] for c in policies]), "",
              "[Published model setups](../../trained_models/README.md#experiment-documents). Exact source directories, "
              "hashes, configurations, validation selection and training wall times are in [inventory.json](inventory.json). "
              "Legacy circle PPO/SAC use tracking-v3 and a different action/observation mapping; their scores are diagnostic "
              "and are excluded from current-interface rankings.", ""]
    lines += sac_details(cases, summary)
    for task, cost in (("figure8", "position"), ("wrist", "pose"), ("circle", "position")):
        lines += [f"## {task} / {cost}", ""]
        chosen = [c for c in cases if c["task"] == task]
        for scenario, title in (("heldout", "Held-out randomized plants"), ("payload_2kg", "Unmodeled +2 kg payload (OOD)")):
            lines += [f"### {title}", "", "TCP position RMSE [mm]; the last column shows failed / total episodes across all four speeds.", "",
                      table(["Controller / model", "0.25x", "0.5x", "0.75x", "1x", "Failures"],
                            [[c["label"] + (" [legacy]" if c["experimental"] else ""),
                              *(fmt(lookup[(c["id"], scenario, speed)]["ee_rmse_mm"]) for speed in protocol["speeds"]),
                              f"{sum(s['failures'] for s in summary if s['case_id']==c['id'] and s['scenario']==scenario)}/"
                              f"{16 if scenario=='heldout' else 4}"] for c in chosen]), ""]
        lines += ["Full-speed held-out orientation, shared objective and constraint diagnostics:", "",
                  table(["Model", "Ori RMS [deg]", "Shared objective", "Speed / accel violations", "Decision p99 [ms]"],
                        [[c["label"], fmt(s["ori_rms_deg"]), fmt(s["ppo_episode_cost"]),
                          f"{s['speed_violations']} / {s['acceleration_violations']}", fmt(s["compute_ms_p99"])]
                         for c in chosen for s in [lookup[(c["id"], "heldout", 1.0)]]]), ""]
    lines += ["## Does the residual improve its base?", "",
              "Paired full-speed held-out tests use the exact embedded gains; no retuning. Positive change means lower TCP RMSE. "
              "Circle uses a fixed candidate base, which was not tuned on circle. Other bases use integration seed-0 gains.", ""]
    paired = []
    for c in policies:
        if c["family"] not in ("Residual PPO", "Residual SAC"):
            continue
        base = next(b for b in cases if b["kind"] == "classical" and b["task"] == c["task"]
                    and b["params"] == c["config"]["residual_base_params"]
                    and b.get("controller_name", b["label"]) == c["config"]["residual_base"])
        b, p = (lookup[(item["id"], "heldout", 1.0)]["ee_rmse_mm"] for item in (base, c))
        paired.append([c["task"], c["label"], fmt(b), fmt(p),
                       "unavailable: failed group" if b is None or p is None else f"{100*(b-p)/b:+.2f}%"])
    lines += [table(["Task", "Residual", "Base [mm]", "Residual [mm]", "RMSE reduction"], paired), "",
              "## Figures", "", "![Tracking versus speed](tracking_vs_speed.png)", "",
              "![Orientation, objective and failures](orientation_objective_failures.png)", "",
              "![Saved training validation curves](learning_curves.png)", "",
              "### Published figure-eight SAC training history", "",
              "![SAC training return, losses and validation](sac_figure8_training_curves.png)", "",
              "The upper panels show episode return and actor/critic losses from the matching local training log. "
              "The lower panels use the validation history shipped with the model; every log validation record "
              "was checked against that history. Red crosses include failed episode prefixes and are diagnostic only. "
              "The published checkpoint is at 400k transitions, the only saved checkpoint with zero failures in all six "
              "validation episodes. Training completed 1M transitions; the final checkpoint failed 1/6 validation episodes. "
              "Recreate this figure with `python -m rl_results.sac_curves`. "
              "[Training values](sac_figure8_training.csv) · [Validation values](sac_figure8_validation.csv) · "
              "[Curve provenance](sac_figure8_curves_provenance.json)", "",
              "## Three-model figure-eight simulation", "",
              f"The viewer synchronizes PPO, SAC and residual PPO in one MuJoCo scene on the **same held-out plant 0 at "
              f"{protocol['demo_speed']:g}x speed**. Each robot has its own independent closed-loop plant rollout; "
              "the shared scene replays these measured joint states on the same clock. Visual offsets only separate the "
              "three copies. This is not a multi-robot collision experiment. The video and scene use actual error scale.", "",
              table(["Model", "Reward", "Selected step", "TCP RMSE [mm]", "Ori RMS [deg]", "Failures"],
                    [[d["label"], d["reward"], f"{d['selected_transitions']:,}", fmt(d["metrics"]["ee_rmse_mm"]),
                      fmt(d["metrics"]["ori_rms_deg"]), str(d["metrics"]["failed"])] for d in demo["models"]]), "",
              "All three demo models completed 1M training transitions. Demo choices use saved validation only. "
              "The SAC model is the available benchmark-compatible shaped-reward checkpoint; it is not integration's "
              "archived tracking-reward SAC. Full 500 Hz joint positions, velocities and timestamps are saved locally "
              "in results/_tmp_rl_summary_rollouts/; [demo.json](demo.json) records their provenance.", "",
              "![Three models in one scene](figure8_three_models.png)", "",
              "![Measured paths and seconds](figure8_demo_traces.png)", "",
              "Replay: `python -m rl_results.view --port 8768`, then open http://localhost:8768/. "
              "Record: `python -m rl_results.view --record`. The animation is local at "
              "`results/videos/rl_figure8_comparison.gif`.", "",
              "## Existing integration results and generalization", "",
              f"Integration already contains [velocity tables]({link}/results/figures/summary_velocity.md), "
              f"[torque tables]({link}/results/figures/summary_torque.md) and "
              f"[robustness sweeps]({link}/results/figures/robustness_sweep.md). These archived results "
              "use their own frozen policies and tuning seeds. They are useful context and are not pooled with this "
              "fresh seed-0 checkpoint comparison. In particular, archived tracking SAC and torque PPO rows are not "
              "measurements of the published shaped SAC / velocity PPO checkpoints scored here.", "",
              "- Fresh generalization tests here: new draws of gripper mass, payload and friction; intermediate test "
              "speeds 0.5 and 0.75 absent from the discrete training speed set; and +2 kg payload beyond the 0–1.5 kg training range.",
              "- Existing integration robustness sweeps cover servo time constant, transport delay, link mass/inertia, "
              "payload up to 3 kg, sensor noise and control rate. Their archived outcomes include failures under some shifts; "
              "robustness is not established merely by completing the nominal task.",
              "- Separate circle-trained policies do not establish zero-shot transfer from figure8 to circle. "
              "The near-singular wrist task is a separate pose objective; raw joint references can be dynamically infeasible, "
              "which motivates the feasible-reference baselines.", "",
              "## To do: experiments needed for complete result figures", "",
              table(["Priority", "Experiment / deliverable", "What is missing"], [
                  ["1", "Multiple training seeds", "Recover archived multi-seed pairs where available; train missing seeds and evaluate at least 0, 1, 2 for each reward/task. Report seed uncertainty. Four plants are not four training seeds."],
                  ["1", "Residual SAC full training/evaluation", "Runner, checkpoint loader, paired evaluation and source-pinned plan are in residual_sac/. Run benchmark-shaped and tracking variants on figure8/position and wrist/pose for full budgets; correctness smoke checks are not trained performance results."],
                  ["1", "SAC reward/task matrix", "Score/publish integration's frozen tracking SAC pairs if recoverable; train/evaluate matched-budget shaped and tracking SAC on wrist/pose and current-interface circle."],
                  ["1", "Matched pure PPO/SAC circle runs", "Current circle pure-policy assets are legacy tracking-v3 diagnostics; train current-interface policies before making a circle algorithm ranking."],
                  ["1", "Publish completed residual pairs", "The four completed local 1M residual runs are measured here but not in the published catalog. Publish selected policy + matching VecNormalize + metadata; replace the old 200k figure8 snapshot."],
                  ["1", "Budget fairness", "Figure8 shaped PPO requested 3M and stopped at 1.428M; run a documented matched 1M comparison. State transitions, wall time, seeds, tuning/selection budget and action/rate differences."],
                  ["1", "Rate and knowledge ablation", "Compare residual vs exact base across seeds; compare 50 Hz classical baselines, residual amplitude 0, and matched authority/preview. Integration has an archived MPC-50Hz result; extend it to these checkpoints."],
                  ["2", "Robustness of these exact checkpoints", "Repeat integration's servo-delay/bandwidth, mass/inertia, noise, payload and rate sweeps with the saved pairs used here; add independent sensor-noise repetitions and more plants."],
                  ["2", "Unseen path / workspace transfer", "Freeze policies and test shifted/scaled/rotated figure8 paths, new orientations/frequencies and zero-shot circle. Separate interpolation, extrapolation and retraining."],
                  ["2", "Near-singularity analysis", "Plot Jacobian singular values/condition number, orientation error, joint speed/acceleration and failure timing; sweep distance to singularity with identical guards."],
                  ["2", "Torque RL asset recovery/evaluation", "Integration has archived torque PPO results; recover corresponding pairs before a fresh torque comparison. Torque SAC/residual availability and training remain unverified."],
                  ["3", "Hardware validation / calibration", "Identify the lab velocity servo and pendant scaling, delay, TCP/payload/friction, then repeat guarded experiments with timestamped ROS logs. Simulator placeholder servo parameters do not establish real-arm accuracy."],
              ]), "",
              "## Reproduce and inspect", "",
              "Use the working MuJoCo + stable-baselines3 environment. From the repository root:", "",
              "```bash", f"git worktree add --detach results/_tmp_rl_benchmark_integration {protocol['benchmark_commit']}",
              "python -m rl_results.benchmark --benchmark-root results/_tmp_rl_benchmark_integration \\",
              "  --residual-models results/_tmp_residual_ppo_push/residual_ppo/models",
              "python -m rl_results.report", "python -m rl_results.view --record", "python -m rl_results.view --port 8768", "```", "",
              "The residual source directory must contain the four completed selected pairs and manifests whose hashes "
              "are in inventory.json; a clean clone currently requires those local artifacts. Native Windows MuJoCo "
              "is blocked by application control on this machine; the run used the WSL Python environment. "
              "A rerun resumes matching episodes and refuses a changed checkpoint/protocol in the same output directory.", "",
              verification_note, "",
              "[Episode CSV](episodes.csv) · [Grouped metrics](summary.json) · [Protocol and model inventory](inventory.json) · "
              "[Demo selection and metrics](demo.json)", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/rl_summary")
    args = parser.parse_args()
    inventory = read(args.results / "inventory.json")
    summary = read(args.results / "summary.json")
    demo = read(args.results / "demo.json")
    from .sac_curves import plot as sac_plot, LOG
    sac_plot(args.results, LOG)
    plots(args.results, inventory, summary, demo)
    document(args.results, inventory, summary, demo)
    print(f"Wrote {args.results / 'README.md'} and result figures")


if __name__ == "__main__":
    main()
