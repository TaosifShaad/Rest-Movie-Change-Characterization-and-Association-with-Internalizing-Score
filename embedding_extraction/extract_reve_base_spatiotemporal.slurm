#!/bin/bash
#SBATCH --job-name=reve_base_frozen
#SBATCH --output=reve_base_%j.out
#SBATCH --error=reve_base_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00

set -euo pipefail

# Submit from embedding_extraction, or set CODE_DIR to that directory.
CODE_DIR="${CODE_DIR:-$SLURM_SUBMIT_DIR}"
PYTHON="${PYTHON:-python}"
MODE="${MODE:-extract}"
case "$MODE" in
  extract|cache) ;;
  *) echo "MODE must be extract or cache" >&2; exit 2 ;;
esac

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONDONTWRITEBYTECODE=1

exec "$PYTHON" -u "$CODE_DIR/extract_reve_base_spatiotemporal.py" "$MODE" "$@"
