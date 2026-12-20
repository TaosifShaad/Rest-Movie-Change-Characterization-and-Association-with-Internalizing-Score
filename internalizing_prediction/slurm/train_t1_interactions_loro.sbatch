#!/bin/bash
#SBATCH --job-name=t1_interactions_loro
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:35:00
#SBATCH --time-min=00:15:00
#SBATCH --gpus-per-node=nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
set -euo pipefail
: "${SLURM_JOB_ID:?Submit with sbatch}"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
PREDICTION_DIR="${PREDICTION_DIR:-$SLURM_SUBMIT_DIR}"
exec "${PYTHON_EXEC:-python}" -u "$PREDICTION_DIR/scripts/train_t1_interactions_loro.py" "$@"
