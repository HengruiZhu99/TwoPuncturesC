#!/bin/bash
#SBATCH --job-name=ecc_analyze
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=%x_%j.log

set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load anaconda3/2024.6

: "${TP_ROOT:?set TP_ROOT}"
: "${WORK_DIR:?set WORK_DIR}"
: "${TRIAL_ID:?set TRIAL_ID}"
: "${TRIAL_DIR:?set TRIAL_DIR}"

BONDI_ARGS=()
if [[ -n "${BONDI_DIR:-}" ]]; then
  BONDI_ARGS=(--bondi-dir "${BONDI_DIR}")
fi

python3 "${TP_ROOT}/validation/hyperboloidal/control_binary_orbit.py" analyze-trial \
  --work-dir "${WORK_DIR}" \
  --trial-id "${TRIAL_ID}" \
  --trial-dir "${TRIAL_DIR}" \
  "${BONDI_ARGS[@]}"
