"""Smoke test: every module and script is the file it claims to be, and imports.

Catches copy/paste mix-ups (e.g. rl_env.py's contents saved over
scripts/tune.py) before they are committed. For each file it checks:
  1. the first docstring line (each file's identity), and
  2. that the file imports cleanly and defines the names others rely on.
Scripts are imported, not run: every script keeps its work under
`if __name__ == "__main__"`.

When you add a file, add a row to FILES.
"""
import ast
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# path: (first docstring line must start with, names the file must define)
FILES = {
    "ur7e_bench/model.py": ("Build MuJoCo models of the UR5e/UR7e", ["build_model", "PlantParams"]),
    "ur7e_bench/references.py": ("Reference trajectories shared by every controller", ["circle", "figure_eight", "wrist_sweep", "TASKS", "feasible_joint_reference"]),
    "ur7e_bench/constraints.py": ("MPC velocity/acceleration constraints", ["velocity_constraints", "VelocityConstraintMonitor"]),
    "ur7e_bench/env.py": ("Shared simulation environment", ["UREnv"]),
    "ur7e_bench/metrics.py": ("Metrics. Norms are stated explicitly", ["tracking_metrics", "episode_cost"]),
    "ur7e_bench/randomization.py": ("Single source of truth for domain randomization", ["sample_plant"]),
    "ur7e_bench/rl_env.py": ("Gymnasium wrapper around the shared UREnv", ["URTrackingEnv", "build_obs"]),
    "ur7e_bench/rl_env_1mm_bonus.py": ("Additive reward adapter", ["URTracking1mmBonusEnv"]),
    "ur7e_bench/tracking_1mm_bonus.py": ("Optional geometric tracking reward", ["tracking_1mm_bonus", "tracking_1mm_components", "reward_parameters"]),
    "ur7e_bench/policy_interface.py": ("Original policy observations", ["build_obs", "velocity_command"]),
    "ur7e_bench/tracking_reward.py": ("Dense millimetre tracking rewards", ["tracking_reward", "pure_tracking_reward"]),
    "ur7e_bench/controllers/base.py": ("Common controller interface", ["Controller", "NominalDynamics"]),
    "ur7e_bench/controllers/classical.py": ("Classical baselines", ["ComputedTorque", "VelocityPIDFeedforward"]),
    "ur7e_bench/controllers/mpc.py": ("Model predictive control on the velocity interface", ["VelocityMPC"]),
    "ur7e_bench/controllers/nmpc.py": ("Task-space nonlinear MPC on the velocity interface", ["TaskSpaceNMPC"]),
    "ur7e_bench/controllers/limiter.py": ("Shared servo command limiter for velocity-interface controllers", ["ServoLimiter", "Limited"]),
    "ur7e_bench/controllers/numpy_policy.py": ("Run a trained PPO policy with NumPy only", ["NumpyMLPPolicy", "load_policy_npz"]),
    "ur7e_bench/controllers/model_ff.py": ("Model-based plant-inversion feedforward + PID on the velocity interface", ["VelocityModelFF"]),
    "ur7e_bench/controllers/pid_gravity.py": ("PID + gravity compensation baseline", ["VelocityPIDGravity", "TorquePIDGravity"]),
    "ur7e_bench/controllers/factory.py": ("Build controllers from tuned parameters", ["make_controller", "NAMES", "TORQUE_NAMES", "FeasibleReference"]),
    "ur7e_bench/controllers/torque_mpc.py": ("Model predictive control on the torque interface", ["TorqueMPC", "TorqueNMPC"]),
    "ur7e_bench/controllers/learned.py": ("Adapter that runs a trained RL policy", ["PolicyController", "load_ppo"]),
    "ur7e_bench/hardware.py": ("Hardware-side logic for the lab UR7e", ["reorder", "StepTestRunner", "validate_plan"]),
    "scripts/tune.py": ("Tune controllers with Optuna on the shared episode cost", ["SPACES", "Converged", "main"]),
    "scripts/evaluate.py": ("Evaluate tuned controllers on a speed sweep", ["main"]),
    "scripts/evaluate_velocity.py": ("Evaluate controllers tuned on randomized plants", ["main", "color"]),
    "scripts/kinematics_check.py": ("Check that the simulation model's kinematics", ["compare", "main"]),
    "scripts/servo_id.py": ("Identify UR's joint velocity servo", ["fit_joint", "plan", "main"]),
    "scripts/train_ppo.py": ("Train a PPO tracking policy", ["main"]),
    "scripts/view_rollout.py": ("View one simulated run in the MuJoCo 3D viewer", ["main"]),
    "scripts/view_browser.py": ("View the benchmark with official MuJoCo Live", ["main", "model_bundle"]),
    "scripts/view_ppo.py": ("Replay a real trained PPO rollout", ["main", "prepare_rollout", "show_replay"]),
    "scripts/trajectories.py": ("Task-space trajectory primitives", ["CircleTrajectory", "FigureEightTrajectory", "RotatingTarget"]),
    "scripts/check_commit.py": ("Pre-commit safety check", ["main"]),
    "scripts/plot_convergence.py": ("Plot tuning convergence", ["plot", "main"]),
    "scripts/reproduce.py": ("Regenerate every result in results/ from the code", ["TUNE", "EVAL", "main"]),
    "scripts/make_figures.py": ("Presentation figures and summary tables", ["main", "load_metrics"]),
    "scripts/record.py": ("Record controller rollouts as GIF/MP4", ["main", "render_rollout"]),
    "scripts/robustness_sweep.py": ("Evaluation-only robustness sweep", ["main", "run_job", "plant_for"]),
    "scripts/make_heatmaps.py": ("Heatmap summaries for slides", ["main", "results_heatmap", "robustness_heatmap"]),
    "scripts/servo_limit_check.py": ("Plant-side check of the acceleration limit", ["main", "controllers"]),
    "scripts/summarize_checks.py": ("One table of the robustness checks", ["main", "cell"]),
    "scripts/find_policy_dir.py": ("Print the folder holding trained PPO policies", ["main", "find"]),
    "scripts/make_rollout_figure.py": ("One rollout per controller, drawn", ["main", "plane_coords"]),
    "scripts/make_clips.py": ("Render the presentation", ["main"]),
    "scripts/export_policy.py": ("Export a trained PPO policy to a NumPy .npz", ["main", "actor_layers"]),
    "scripts/hw_rehearse.py": ("Rehearse a hardware run in simulation", ["main", "rehearse"]),
    "scripts/tuck_home_view.py": ("Tuck vs HOME view: the figure-8 around HOME_Q and around the tuck pose", ["main", "run_both"]),
    "scripts/tuck_demo.py": ("Tuck demo: MPC, PID+g and PPO tracking the figure-8 around the lab tuck pose", ["main", "lineup", "render_panel"]),
    "scripts/view.py": ("Watch a tuned controller track a task in the MuJoCo 3D viewer", ["main", "simulate", "add_path"]),
    "scripts/hw_record.py": ("Record /joint_states from the lab UR7e", ["main"]),
    "scripts/hw_step_test.py": ("Play a single-joint velocity step plan", ["main"]),
}


def _module_name(rel: str) -> str:
    return rel[:-3].replace("/", ".")


@pytest.mark.parametrize("rel", sorted(FILES))
def test_file_is_what_it_claims_and_imports(rel):
    path = ROOT / rel
    assert path.exists(), f"{rel} is missing"
    prefix, names = FILES[rel]
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    first = doc.splitlines()[0] if doc else "<no docstring>"
    assert first.startswith(prefix), (
        f"{rel} starts with {first!r}, expected {prefix!r}: was another file's content saved here?")
    if rel.startswith("ur7e_bench/"):
        mod = importlib.import_module(_module_name(rel))
    else:
        spec = importlib.util.spec_from_file_location(f"script_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses resolve postponed annotations through sys.modules
        spec.loader.exec_module(mod)
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"{rel} does not define {missing}"


def test_every_python_file_is_listed():
    found = {str(p.relative_to(ROOT)).replace("\\", "/")
             for d in ("ur7e_bench", "ur7e_bench/controllers", "scripts")
             for p in (ROOT / d).glob("*.py") if p.name != "__init__.py"}
    unlisted = sorted(found - set(FILES))
    assert not unlisted, f"add these files to FILES in tests/test_files.py: {unlisted}"
