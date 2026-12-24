#!/bin/bash
#SBATCH --job-name=ecc_mid_leg
#SBATCH --qos=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint="a100&nomig"
#SBATCH --exclude=della-l09g6
#SBATCH --time=20:00:00

set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load cmake/3.30.8 cudatoolkit/12.6 openmpi/cuda-12.6/gcc/4.1.6 anaconda3/2024.6
export OMP_NUM_THREADS=4 OMP_PROC_BIND=spread OMP_PLACES=threads

: "${RUN_DIR:?set RUN_DIR}"
: "${FIELDS_FILE:?set FIELDS_FILE}"
: "${BIN:?set BIN}"
: "${SCRIPT_PATH:?set SCRIPT_PATH}"

T_END="${T_END:-850.0}"
NGPU="${NGPU:-1}"
MIN_ALPHA_FLOOR="${MIN_ALPHA_FLOOR:-1e-4}"
MAX_H_OUT="${MAX_H_OUT:-0.2}"
MAX_LEGS="${MAX_LEGS:-6}"
MAX_WALL_S="${MAX_WALL_S:-69000}"
MIN_PROGRESS_M="${MIN_PROGRESS_M:-10.0}"
JOB_NAME="${SLURM_JOB_NAME:-ecc_mid_leg}"
B="0.20655263064869642"
SEL_RADII_PROD="0.525,0.625,0.640291664186259,0.655155460467769,0.670019256749279,0.684883053030789,0.699746849312299,0.714610645593809,0.729474441875319,0.775,0.82,0.845,0.87,0.895,0.921,0.94,0.97,1.0"

LEG_FILE="${RUN_DIR}/leg_count.txt"
mkdir -p "${RUN_DIR}/jets" "${RUN_DIR}/logs"
cd "${RUN_DIR}"

CUR_LEG=0
if [[ -s "${LEG_FILE}" ]]; then
  CUR_LEG="$(cat "${LEG_FILE}" | tr -d '[:space:]')"
fi
LEG=$((CUR_LEG + 1))
echo "${LEG}" > "${LEG_FILE}"

echo "================ [$(date)] Host: $(hostname) | JobID: ${SLURM_JOB_ID:-local} | MID Leg ${LEG}/${MAX_LEGS} | NGPU=${NGPU} | T_END=${T_END} ================"
nvidia-smi -L || true

if [[ ! -s "${FIELDS_FILE}" ]]; then
  echo "FATAL: Missing ID fields file ${FIELDS_FILE}"
  exit 1
fi

read_last_t() {
  python3 - "$1" <<'PY'
import csv, sys
try:
    with open(sys.argv[1]) as f:
        rows = list(csv.DictReader(f))
    print(f"{float(rows[-1]['t']):.10e}" if rows else "0.0")
except FileNotFoundError:
    print("0.0")
PY
}

RESTART_ARGS=()
T_PRE="0.0"
if [[ -s "${RUN_DIR}/ckpt.bin" ]]; then
  T_PRE="$(read_last_t "${RUN_DIR}/diag.csv")"
  echo "[$(date)] Resuming MID from ${RUN_DIR}/ckpt.bin (T_PRE=${T_PRE})"
  RESTART_ARGS=(--restart "${RUN_DIR}/ckpt.bin")
else
  echo "[$(date)] Starting fresh MID from ${FIELDS_FILE} (T_PRE=${T_PRE})"
fi

CMD=(
  "${BIN}"
  --hyp_id_file "${FIELDS_FILE}"
  --np 11 --fd_inner 36 --s_subdiv_hole 2 --s_subdiv_trans 2
  --b "${B}" --R_trans_in 0.525 --R_trans_out 0.625
  --L_spec 0.0088 --shell_radii "${SEL_RADII_PROD}" --rotate_outer 0 --outer_six_patch 1
  --filter_rate 2.0 --filter_rate_inner 10.0 --scri_filter_mode 3d --scri_filter_rate 0.25 --filter_q 12
  --filter_q_ang 10 --filter_rate_ang 1.0 --filter_ang_taper_r0 0.92 --filter_ang_taper_r1 0.97
  --blend_gamma2 1 --gamma2_inner 0.5 --gamma2 12.0 --ko_sigma 0.3
  --a_floor 0.08 --scri_penalty 0.50 --allow_id_sha_mismatch 0
  --balance_inner_reference 1 --outer_lapse_damping 0.25
  --lapse_damp_window_amp 0.50 --lapse_damp_window_r0 0.74 --lapse_damp_window_r1 0.94 --lapse_damp_window_w 0.04
  --p8_shift 0 --enforce_equatorial_symmetry 0 --symmetrize_id_z 1 --enable_remnant_tracking 1
  --R_trans_in_rem 0.25 --R_trans_out_rem 0.625
  --cav_lapse_damp 0.50 --cav_damp_r0 0.645 --cav_damp_r1 0.92 --cav_damp_w 0.04
  --enable_handoff 1 --D_handoff_phys 1.25 --handoff_box_xy 1.10 --handoff_box_z 0.95
  --enable_regrid 1 --regrid_delay 12.0 --regrid_box_phys 0.50
  --stepper lts_rk4 --max_lts_levels 6 --cfl_max 0.42 --lb_mode level_sfc
  --t_end "${T_END}" --max_wall_s "${MAX_WALL_S}" --ckpt_dt 25.0
  --print_every 0 --scri_every 0 --ah_every 0 --psi4_every 0
  --print_dt 1.0 --scri_startup_dt 0.0625 --scri_startup_t 10.0 --scri_dt 0.25
  --ah_dt 1.0 --ah_ell 8 --diag_jump_detail 1
  --diag_csv "${RUN_DIR}/diag.csv"
  --scri_csv "${RUN_DIR}/scri.csv"
  --scri_jets_dir "${RUN_DIR}/jets"
  --traj_csv "${RUN_DIR}/traj.csv"
  --ah_csv "${RUN_DIR}/ah.csv"
  --ah_akv_csv "${RUN_DIR}/ah_akv.csv"
  --ah_shapes_jsonl "${RUN_DIR}/ah_shapes.jsonl"
  --constraints_ext_csv "${RUN_DIR}/constraints_ext.csv"
  --ckpt_out "${RUN_DIR}/ckpt.bin"
  "${RESTART_ARGS[@]}"
)

set +e
srun --ntasks="${NGPU}" --ntasks-per-node="${NGPU}" --gpus="${NGPU}" "${CMD[@]}"
RC=$?
set -e
echo "[$(date)] Solver exited with RC=${RC}"
if [[ "${RC}" -ne 0 ]]; then
  echo "FATAL: Solver failed with RC=${RC}; NOT resubmitting."
  exit "${RC}"
fi

if [[ ! -s "${RUN_DIR}/ckpt.bin" ]]; then
  echo "FATAL: Missing checkpoint ${RUN_DIR}/ckpt.bin after RC=0 exit; NOT resubmitting."
  exit 2
fi

HEALTH_OUT="$(python3 - "${RUN_DIR}/diag.csv" "${T_PRE}" "${T_END}" "${MIN_ALPHA_FLOOR}" "${MAX_H_OUT}" "${MIN_PROGRESS_M}" <<'PY'
import csv, math, sys
diag_path = sys.argv[1]
t_pre = float(sys.argv[2])
t_end = float(sys.argv[3])
min_alpha_floor = float(sys.argv[4])
max_h_limit = float(sys.argv[5])
min_prog = float(sys.argv[6])

with open(diag_path) as f:
    rows = list(csv.DictReader(f))
if not rows:
    print("FAIL empty diag.csv")
    sys.exit(3)
last = rows[-1]
t_post = float(last["t"])
min_alpha = min(float(r["min_alpha"]) for r in rows)
min_w = min(float(r["min_W"]) for r in rows)
max_h = max(float(r["max_H_out"]) for r in rows)
for k, v in (("t_post", t_post), ("min_alpha", min_alpha), ("min_W", min_w), ("max_H_out", max_h)):
    if not math.isfinite(v):
        print(f"FAIL nonfinite {k}={v}")
        sys.exit(3)
if min_alpha <= min_alpha_floor:
    print(f"FAIL min_alpha={min_alpha:.6e} <= floor {min_alpha_floor:.3e} at t={t_post:.3f}")
    sys.exit(3)
if min_w <= 0.0:
    print(f"FAIL min_W={min_w:.6e} <= 0 at t={t_post:.3f}")
    sys.exit(3)
if max_h > max_h_limit:
    print(f"FAIL max_H_out={max_h:.6e} > limit {max_h_limit:.3e} at t={t_post:.3f}")
    sys.exit(3)
if t_post >= t_end - 0.5:
    print(f"DONE t={t_post:.3f} >= t_end={t_end:.3f} min_alpha={min_alpha:.3e} max_H_out={max_h:.3e}")
    sys.exit(0)
if (t_post - t_pre) < min_prog:
    print(f"FAIL insufficient progress delta_t={t_post - t_pre:.3f} < {min_prog:.3f} (t_pre={t_pre:.3f}, t_post={t_post:.3f})")
    sys.exit(3)
print(f"CONTINUE t={t_post:.3f} delta_t={t_post - t_pre:.3f} min_alpha={min_alpha:.3e} max_H_out={max_h:.3e}")
PY
)"
H_RC=$?
echo "[$(date)] Health/progress check: ${HEALTH_OUT}"
if [[ "${H_RC}" -ne 0 ]]; then
  echo "[$(date)] GUARD FAIL; NOT resubmitting."
  exit "${H_RC}"
fi

if [[ "${HEALTH_OUT}" == DONE* ]]; then
  echo "[$(date)] Target time T_END=${T_END} reached cleanly."
  if [[ -n "${POST_LOOP_SCRIPT:-}" && -s "${POST_LOOP_SCRIPT}" ]]; then
    echo "[$(date)] Triggering autonomous post-evolution loop step: ${POST_LOOP_SCRIPT}"
    mkdir -p "${WORK_DIR}/logs"
    sbatch \
      --job-name="ecc_mid_post_${ITER_NUM:-1}" \
      --output="${WORK_DIR}/logs/%x_%j.log" \
      --export="ALL,TP_ROOT=${TP_ROOT},WORK_DIR=${WORK_DIR},TRIAL_ID=${TRIAL_ID},TRIAL_DIR=${RUN_DIR},ITER_NUM=${ITER_NUM:-1},MAX_ITER=${MAX_ITER:-3},T_END_NEXT=${T_END_NEXT:-1100.0},OBSERVABLE=${OBSERVABLE:-bondi-news},BONDI_TOOL=${BONDI_TOOL},KRYLOV_LIB=${KRYLOV_LIB},COORDS_IN=${COORDS_IN},PREV_SOLUTION_NPZ=${PREV_SOLUTION_NPZ},BIN=${BIN},EVOLVE_SCRIPT=${SCRIPT_PATH},POST_LOOP_SCRIPT=${POST_LOOP_SCRIPT},NGPU=${NGPU},MIN_ALPHA_FLOOR=${MIN_ALPHA_FLOOR},MAX_H_OUT=${MAX_H_OUT},MAX_LEGS=${MAX_LEGS},MAX_WALL_S=${MAX_WALL_S}" \
      "${POST_LOOP_SCRIPT}"
  fi
  exit 0
fi

if [[ "${LEG}" -ge "${MAX_LEGS}" ]]; then
  echo "[$(date)] MAX_LEGS=${MAX_LEGS} reached; NOT resubmitting."
  exit 0
fi

if squeue -u "${USER}" -n "${JOB_NAME}" -t PENDING,RUNNING -h | grep -vq "^[[:space:]]*${SLURM_JOB_ID}"; then
  echo "[$(date)] Sibling ${JOB_NAME} already queued/running; NOT resubmitting."
  exit 0
fi

echo "[$(date)] Auto-resubmitting leg $((LEG + 1))/${MAX_LEGS} for ${JOB_NAME} (NGPU=${NGPU})..."
CPUS_PER_TASK=8
if [[ "${NGPU}" -ge 2 ]]; then CPUS_PER_TASK=4; fi
sbatch \
  --job-name="${JOB_NAME}" \
  --ntasks="${NGPU}" --ntasks-per-node="${NGPU}" --cpus-per-task="${CPUS_PER_TASK}" --gres="gpu:a100:${NGPU}" --time=20:00:00 \
  --output="${RUN_DIR}/logs/evolve_%x_%j.log" \
  --export="ALL,RUN_DIR=${RUN_DIR},FIELDS_FILE=${FIELDS_FILE},T_END=${T_END},BIN=${BIN},NGPU=${NGPU},MIN_ALPHA_FLOOR=${MIN_ALPHA_FLOOR},MAX_H_OUT=${MAX_H_OUT},MAX_LEGS=${MAX_LEGS},MAX_WALL_S=${MAX_WALL_S},MIN_PROGRESS_M=${MIN_PROGRESS_M},SCRIPT_PATH=${SCRIPT_PATH},POST_LOOP_SCRIPT=${POST_LOOP_SCRIPT:-},TP_ROOT=${TP_ROOT:-},WORK_DIR=${WORK_DIR:-},TRIAL_ID=${TRIAL_ID:-},ITER_NUM=${ITER_NUM:-1},MAX_ITER=${MAX_ITER:-3},T_END_NEXT=${T_END_NEXT:-1100.0},OBSERVABLE=${OBSERVABLE:-bondi-news},BONDI_TOOL=${BONDI_TOOL:-},KRYLOV_LIB=${KRYLOV_LIB:-},COORDS_IN=${COORDS_IN:-},PREV_SOLUTION_NPZ=${PREV_SOLUTION_NPZ:-}" \
  "${SCRIPT_PATH}"
