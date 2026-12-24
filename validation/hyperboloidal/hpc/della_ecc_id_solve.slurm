#!/bin/bash
#SBATCH --job-name=ecc_id_solve
#SBATCH --qos=gpu-test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint="a100&nomig"
#SBATCH --exclude=della-l09g6
#SBATCH --time=00:25:00
#SBATCH --output=%x_%j.log

set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load cmake/3.30.8 cudatoolkit/12.6 openmpi/cuda-12.6/gcc/4.1.6 anaconda3/2024.6
export OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads

: "${TP_ROOT:?set TP_ROOT}"
: "${TRIAL_DIR:?set TRIAL_DIR}"
: "${KRYLOV_LIB:?set KRYLOV_LIB}"
: "${INIT_ARCHIVE:?set INIT_ARCHIVE}"
: "${COORDS_IN:?set COORDS_IN}"
: "${FIELDS_OUT:?set FIELDS_OUT}"
TOL="${TOL:-1e-7}"

export PYTHONPATH="${TP_ROOT}/python"
python3 "${TP_ROOT}/validation/hyperboloidal/control_binary_orbit.py" prepare-id \
  --trial-dir "${TRIAL_DIR}" \
  --krylov-library "${KRYLOV_LIB}" \
  --initial-archive "${INIT_ARCHIVE}" \
  --coords-in "${COORDS_IN}" \
  --fields-out "${FIELDS_OUT}" \
  --tolerance "${TOL}" \
  --walltime 1200
