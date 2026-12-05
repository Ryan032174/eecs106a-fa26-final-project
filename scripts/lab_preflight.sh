#!/usr/bin/env bash
# Lab preflight before any hardware session (run inside `distrobox enter ros2`):
#   bash ~/eecs106a-fa26-final-project/scripts/lab_preflight.sh
# Pulls integration, rebuilds the node (a plain colcon build copies the code, so a pull alone
# does not update what `ros2 run` executes), checks the installed node is the current one,
# checks the policy files, and rehearses the hardware shortlist. Moves nothing.
# Workspace path: WS=~/ros_workspaces/project by default (override: WS=/path bash lab_preflight.sh).
set -u
REPO="${UR7E_BENCH_ROOT:-$HOME/eecs106a-fa26-final-project}"
WS="${WS:-$HOME/ros_workspaces/project}"
ok=(); bad=()
check() { if [ "$1" = 0 ]; then ok+=("$2"); echo "  ok: $2"; else bad+=("$2"); echo "  FAILED: $2"; fi; }

echo "== 1. update the repo ($REPO)"
cd "$REPO" || exit 1
[ "$(git branch --show-current)" = integration ]; check $? "on branch integration (git checkout integration)"
git pull --ff-only origin integration; check $? "git pull"
echo "  at: $(git log --oneline -1)"
if git rev-parse --verify -q origin/integration >/dev/null; then
  [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/integration)" ]
  check $? "lab PC is at origin/integration ($(git log --oneline -1 origin/integration))"
fi

echo "== 2. rebuild the node ($WS)"
( cd "$WS" && colcon build --packages-select pid_gravity_control ) ; check $? "colcon build"
# colcon's setup.bash reads unset variables (COLCON_TRACE, ...): not under set -u
# shellcheck disable=SC1091
set +u; source "$WS/install/setup.bash"; set -u
python3 -c "import pid_gravity_control.build as b, sys; sys.exit(0 if hasattr(b, 'branch_offsets') else 1)"
check $? "installed node is the current version (start-pose check, joint-turn offsets)"
python3 -c "import inspect, sys, pid_gravity_control.hardware_node as h, pid_gravity_control.session as s; \
sys.exit(0 if 'watchdog_s' in inspect.getsource(h) and 'notify_sent' in inspect.getsource(s) else 1)"
check $? "installed node has the Dec 3 safety layer (watchdog, NaN guards, observer feedback)"
python3 -c "import inspect, sys, pid_gravity_control.hardware_node as h; \
sys.exit(0 if 'install_stop_signals' in inspect.getsource(h) else 1)"
check $? "installed node stops cleanly on kill / closed terminal and ignores Ctrl-Z (Dec 5)"
# NumPy 2 in ~/.local shadows the lab's NumPy 1 and breaks the system SciPy (r2d2, Dec 4)
python3 -c "import os, sys, numpy, scipy.linalg, scipy.optimize; print('  numpy', numpy.__version__, 'from', numpy.__file__); \
sys.exit(1 if numpy.__version__[0] >= '2' and numpy.__file__.startswith(os.path.expanduser('~')) else 0)"
check $? "SciPy imports and no NumPy 2 in your home folder (if not: python3 -m pip uninstall -y numpy, then rerun this script)"

echo "== 3. policy files"
for f in hardware/ppo_tracking_figure8_position_seed0.npz hardware/residual_figure8_position_seed0.npz; do
  [ -f "$REPO/$f" ]; check $? "$f present"
done

echo "== 4. rehearsal of the shortlist (figure-8, 0.25x, node code path)"
python3 scripts/hw_rehearse.py --all --speed 0.25 | tee /tmp/rehearse_preflight.txt
n_ok=$(grep -c " ok:" /tmp/rehearse_preflight.txt)
[ "$n_ok" -ge 5 ]; check $? "rehearsal: $n_ok of 5 controllers ok"
n_slow=$(grep -c "TOO SLOW" /tmp/rehearse_preflight.txt)
[ "$n_slow" -eq 0 ]; check $? "rehearsal: $n_slow controllers TOO SLOW for the 10 ms loop"

echo
echo "== summary: ${#ok[@]} ok, ${#bad[@]} failed"
for b in "${bad[@]}"; do echo "  FAILED: $b"; done
echo "Next, in every terminal that runs the node:  source $WS/install/setup.bash"
if [ "${#bad[@]}" -gt 0 ]; then
  echo "Something failed: dry runs only for now; post this output in the group."
  exit 1
fi
echo "All good. With a TA present, follow docs/HARDWARE_KIT.md 'Visit 2'."
