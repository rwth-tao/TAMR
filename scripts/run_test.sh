#!/usr/bin/env bash
# Evaluate a trained TAMR policy deterministically (one rollout).
#
# Usage:
#   MAIA_BIN=/abs/path/to/maia scripts/run_test.sh <config.yaml> \
#       <checkpoint.pt> <properties.toml> <solver_ranks> [rollout_steps]
#
# Environment variables:
#   PYTHON    Python interpreter (default: the first python3 on PATH).
#   MPIRUN    MPI launcher (default: mpirun).
#   MAIA_BIN  m-AIA executable (required).
#
# Outputs are written under <config.env.data_path>/test/.
set -euo pipefail

CFG=${1:?missing config.yaml}
CKPT=${2:?missing checkpoint.pt}
TOML=${3:?missing properties.toml}
NPROC=${4:?missing solver rank count}
STEPS=${5:-}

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

EXTRA=()
if [ -n "$STEPS" ]; then
  EXTRA=(--eval_rollout_steps "$STEPS")
fi

"$MPIRUN" -np 1 "$PYTHON" ../torchRL_examples/test_policy.py \
  --config_file "$CFG" \
  --ckpt_path "$CKPT" \
  "${EXTRA[@]}" \
  : -np "$NPROC" "$MAIA_BIN" "$TOML"
