#!/usr/bin/env bash
# Train a TAMR policy as the Python member of an MPI MPMD pair.
#
# Usage:
#   MAIA_BIN=/abs/path/to/maia scripts/run_train.sh <ppo|td3|ddpg> \
#       <config.yaml> <properties.toml> <solver_ranks> [episodes]
#
# Environment variables:
#   PYTHON    Python interpreter (default: the first python3 on PATH).
#   MPIRUN    MPI launcher (default: mpirun).
#   MAIA_BIN  m-AIA executable (required).
#
# One mpirun call advances one episode; each episode restarts the solver from
# the YAML "restart" file and carries the neural-network checkpoint across
# episodes through --resume.
set -euo pipefail

ALG=${1:?usage: run_train.sh <ppo|td3|ddpg> <config.yaml> <properties.toml> <solver_ranks> [episodes]}
CFG=${2:?missing config.yaml}
TOML=${3:?missing properties.toml}
NPROC=${4:?missing solver rank count}
EPISODES=${5:-1}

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

for i in $(seq 1 "$EPISODES"); do
  echo "=== ${ALG}: episode ${i}/${EPISODES} ==="
  "$MPIRUN" -np 1 "$PYTHON" ../torchRL_examples/"${ALG}".py \
    --config_file "$CFG" \
    --resume \
    --max_episodes 1 \
    : -np "$NPROC" "$MAIA_BIN" "$TOML"
done
