#!/bin/bash
#SBATCH --job-name=t1_lfs_compare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PREDICTION_DIR="${PREDICTION_DIR:-$SLURM_SUBMIT_DIR}"
exec "${PYTHON_EXEC:-python}" -u "$PREDICTION_DIR/scripts/compare_t1_late_fusion_single_loro.py" "$@"
