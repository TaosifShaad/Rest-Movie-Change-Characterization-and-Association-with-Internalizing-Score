#!/bin/bash
#SBATCH --job-name=raw_spectral
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=raw_spectral_%j.out
set -euo pipefail
CODE_DIR="${CODE_DIR:-$SLURM_SUBMIT_DIR}"
PYTHON="${PYTHON:-python}"
MODE="${MODE:-extract}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
case "$MODE" in
  extract) SCRIPT=extract_spectral_features.py ;;
  analyze) SCRIPT=analyze_spectral_changes.py ;;
  *) echo "MODE must be extract or analyze" >&2; exit 2 ;;
esac
exec "$PYTHON" -u "$CODE_DIR/$SCRIPT" "$@"
