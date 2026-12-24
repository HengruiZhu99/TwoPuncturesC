#!/bin/bash
#SBATCH --job-name=ecc_id_cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:35:00
#SBATCH --output=%x_%j.log

set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load anaconda3/2024.6
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

: "${TP_ROOT:?set TP_ROOT}"
: "${TRIAL_DIR:?set TRIAL_DIR}"
: "${KRYLOV_LIB:?set KRYLOV_LIB}"
: "${COORDS_IN:?set COORDS_IN}"
: "${FIELDS_OUT:?set FIELDS_OUT}"
TOL="${TOL:-1e-7}"

EXTRA_ARGS=()
if [[ -n "${EXISTING_ARCHIVE:-}" ]]; then
  EXTRA_ARGS+=(--existing-archive "${EXISTING_ARCHIVE}")
elif [[ -n "${INIT_ARCHIVE:-}" ]]; then
  EXTRA_ARGS+=(--initial-archive "${INIT_ARCHIVE}")
fi

export PYTHONPATH="${TP_ROOT}/python"
python3 "${TP_ROOT}/validation/hyperboloidal/control_binary_orbit.py" prepare-id \
  --trial-dir "${TRIAL_DIR}" \
  --krylov-library "${KRYLOV_LIB}" \
  --coords-in "${COORDS_IN}" \
  --fields-out "${FIELDS_OUT}" \
  --tolerance "${TOL}" \
  --walltime 1600 \
  "${EXTRA_ARGS[@]}"
