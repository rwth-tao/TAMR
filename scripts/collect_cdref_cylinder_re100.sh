#!/usr/bin/env bash
# Collect the reference drag trajectory for Case I (cylinder, Re=100).
#
# The reference is measured on the uniformly refined level-10 grid (the AMR
# ceiling), restarting from rladp_main/out_fine/restart_5000. The run takes
# 25 environment steps of 400 solver substeps and writes the drag history to
# runs_fine_re100_main/run_0001/cd_sw1.npy, which is copied to
# data/cd_ref/cd_ref_re100_main.npy.
#
# Usage:
#   MAIA_BIN=/abs/path/to/maia scripts/collect_cdref_cylinder_re100.sh [solver_ranks]
#
# Environment variables: PYTHON, MPIRUN, MAIA_BIN (see run_train.sh).
set -euo pipefail

NPROC=${1:-40}
CASE=envs/cylinder/default_configuration_files/Cylinder_2D_Re100
CFG=$CASE/config_cylinder_cdref_re100_main.yaml
TOML=$CASE/rladp_main/properties_run_rl_fine.toml

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-$(command -v python3)}
MPIRUN=${MPIRUN:-mpirun}
MAIA_BIN=${MAIA_BIN:?set MAIA_BIN to the m-AIA executable}

cd "$REPO_ROOT/tamr"
case "$MAIA_BIN" in
  /*) ;;
  *) MAIA_BIN="$PWD/$MAIA_BIN" ;;
esac
[ -x "$MAIA_BIN" ] || { echo "m-AIA executable not found or not executable: $MAIA_BIN" >&2; exit 1; }

"$MPIRUN" -np 1 "$PYTHON" maia_env_core.py \
  --config_file "$CFG" \
  --numTimesteps 25 \
  --resetInterval 999 \
  --run_id run_0001 \
  --out_dir runs_fine_re100_main \
  : -np "$NPROC" "$MAIA_BIN" "$TOML"

cp runs_fine_re100_main/run_0001/cd_sw1.npy data/cd_ref/cd_ref_re100_main.npy
echo "cd_ref written: $PWD/data/cd_ref/cd_ref_re100_main.npy"
