#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=characterization-%j.out
set -euo pipefail
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
stage="$1"
shift
case "$stage" in
    prepare) script=prepare_representations.py ;;
    c1) script=c1_spectral_information.py ;;
    c2) script=c2_repeatability.py ;;
    c3) script=c3_demographic_information.py ;;
    c4) script=c4_representational_structure.py ;;
    *) echo "Expected prepare, c1, c2, c3 or c4" >&2; exit 2 ;;
esac
cd "${CHARACTERIZATION_DIR:-$SLURM_SUBMIT_DIR}"
exec "${PYTHON_EXEC:-python}" -B "$script" "$@"
