#!/bin/bash
#SBATCH --job-name=ecc_mid_post
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:50:00

set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load anaconda3/2024.6
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

: "${TP_ROOT:?set TP_ROOT}"
: "${WORK_DIR:?set WORK_DIR}"
: "${TRIAL_ID:?set TRIAL_ID}"
: "${TRIAL_DIR:?set TRIAL_DIR}"
: "${BONDI_TOOL:?set BONDI_TOOL}"
: "${KRYLOV_LIB:?set KRYLOV_LIB}"
: "${COORDS_IN:?set COORDS_IN}"
: "${PREV_SOLUTION_NPZ:?set PREV_SOLUTION_NPZ}"
: "${BIN:?set BIN}"
: "${EVOLVE_SCRIPT:?set EVOLVE_SCRIPT}"
: "${POST_LOOP_SCRIPT:?set POST_LOOP_SCRIPT}"

ITER_NUM="${ITER_NUM:-1}"
MAX_ITER="${MAX_ITER:-3}"
T_END_NEXT="${T_END_NEXT:-1100.0}"
OBSERVABLE="${OBSERVABLE:-bondi-news}"
NGPU="${NGPU:-1}"
MIN_ALPHA_FLOOR="${MIN_ALPHA_FLOOR:-1e-4}"
MAX_H_OUT="${MAX_H_OUT:-0.2}"
MAX_LEGS="${MAX_LEGS:-6}"
NEXT_MAX_WALL_S="${NEXT_MAX_WALL_S:-69000}"

echo "================ [$(date)] Autonomous MID Post-Loop Step | Trial=${TRIAL_ID} | Iter=${ITER_NUM}/${MAX_ITER} | Obs=${OBSERVABLE} ================"

# 1. Extract Bondi news N_{lm}, strain h_{lm} from jets/ (skip if already extracted for this trial).
BONDI_DIR="${TRIAL_DIR}/bondi"
if [[ ! -s "${BONDI_DIR}/bondi_news.npz" ]]; then
  echo "[$(date)] Extracting Bondi news from ${TRIAL_DIR}/jets -> ${BONDI_DIR}"
  mkdir -p "${BONDI_DIR}"
  python3 "${BONDI_TOOL}" --jets_dir "${TRIAL_DIR}/jets" --output_dir "${BONDI_DIR}" --lmax 4 --stride 2
fi

# 2. Run analyze-trial with both trajectory and Bondi news cross-check + strict AKV gate.
export PYTHONPATH="${TP_ROOT}/python"
set +e
python3 "${TP_ROOT}/validation/hyperboloidal/control_binary_orbit.py" analyze-trial \
  --work-dir "${WORK_DIR}" \
  --trial-id "${TRIAL_ID}" \
  --trial-dir "${TRIAL_DIR}" \
  --bondi-dir "${BONDI_DIR}" \
  --require-akv \
  --observable "${OBSERVABLE}"
AN_RC=$?
set -e

if [[ "${AN_RC}" -ne 0 ]]; then
  echo "[$(date)] analyze-trial FAILED (RC=${AN_RC}); writing STOPPED_${TRIAL_ID}.json"
  python3 - "${WORK_DIR}" "${TRIAL_ID}" "${AN_RC}" <<'PY'
import json, sys
from pathlib import Path
wd, tid, rc = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
(wd / f"STOPPED_{tid}.json").write_text(json.dumps({"trial_id": tid, "reason": f"analyze_failed_rc_{rc}"}, indent=2) + "\n")
PY
  exit "${AN_RC}"
fi

# 3. Inspect convergence, rejection, phase-mismatch probe flag, and iteration budget.
DECISION="$(python3 - "${WORK_DIR}" "${TRIAL_ID}" "${ITER_NUM}" "${MAX_ITER}" "${OBSERVABLE}" <<'PY'
import json, sys
from pathlib import Path
wd, tid, it, max_it, obs = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
ctrl = json.loads((wd / "controller_state.json").read_text())
manifest = json.loads((wd / "manifest.json").read_text())
rep = json.loads((Path(manifest["trials"][tid]["report_path"])).read_text())
ev = manifest["trials"][tid].get("update_event") or {}
ecc_key = "bondi_eccentricity" if obs == "bondi-news" else "eccentricity"
ecc = rep.get(ecc_key) or rep.get("eccentricity") or {}
e_val = (ecc.get("primary") or {}).get("e_omega")
term = ctrl.get("terminal_status")
target = float(ctrl.get("target_eccentricity", 1.0e-3))

if term in ("converged", "measurement_floor") or (e_val is not None and float(e_val) < target):
    out = {"status": term, "e_omega": e_val, "target": target, "trial_id": tid, "iteration": it, "observable": obs}
    (wd / "CONVERGED.json").write_text(json.dumps(out, indent=2) + "\n")
    print("CONVERGED")
elif ev.get("accepted") is False:
    out = {"reason": "trial_rejected", "event": ev, "trial_id": tid, "iteration": it}
    (wd / f"STOPPED_{tid}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("STOP_REJECTED")
elif ev.get("probe_recommended") is True:
    out = {"reason": "probe_recommended", "event": ev, "trial_id": tid, "iteration": it}
    (wd / f"STOPPED_{tid}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("STOP_PROBE")
elif it >= max_it:
    out = {"reason": "max_iter_reached", "e_omega": e_val, "trial_id": tid, "iteration": it, "max_iter": max_it}
    (wd / f"STOPPED_{tid}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("STOP_MAX_ITER")
else:
    print("CONTINUE")
PY
)"
echo "[$(date)] Loop decision: ${DECISION}"
if [[ "${DECISION}" != "CONTINUE" ]]; then
  exit 0
fi

# 4. Propose next trial momenta via safeguarded Good-Broyden update.
NEXT_ITER=$((ITER_NUM + 1))
NEXT_TRIAL_ID="trial_$(printf '%03d' "${NEXT_ITER}")_iter${NEXT_ITER}"
NEXT_TRIAL_DIR="${WORK_DIR}/${NEXT_TRIAL_ID}"
mkdir -p "${NEXT_TRIAL_DIR}/logs" "${NEXT_TRIAL_DIR}/jets"

echo "[$(date)] Proposing ${NEXT_TRIAL_ID}..."
python3 "${TP_ROOT}/validation/hyperboloidal/control_binary_orbit.py" propose \
  --work-dir "${WORK_DIR}" \
  --trial-id "${NEXT_TRIAL_ID}"

# 5. Warm-start CTT ID solve on CPU + interior shear + export onto mid_coords.bin.
echo "[$(date)] Preparing warm-started ID for ${NEXT_TRIAL_ID} from ${PREV_SOLUTION_NPZ}..."
python3 "${TP_ROOT}/validation/hyperboloidal/control_binary_orbit.py" prepare-id \
  --trial-dir "${NEXT_TRIAL_DIR}" \
  --krylov-library "${KRYLOV_LIB}" \
  --initial-archive "${PREV_SOLUTION_NPZ}" \
  --coords-in "${COORDS_IN}" \
  --fields-out "${NEXT_TRIAL_DIR}/fields.bin" \
  --tolerance 1e-7 \
  --walltime 1800

# Verify physical H/M/boundary residuals < 1e-6 before submitting GPU evolution.
python3 - "${NEXT_TRIAL_DIR}/export_receipt.json" <<'PY'
import json, sys
rec = json.loads(open(sys.argv[1]).read())
res = rec.get("physical_residuals") or {}
for k in ("physical_H_linf", "physical_M_covector_linf", "boundary_linf"):
    v = float(res.get(k, 1.0))
    if not (v < 1.0e-6):
        raise SystemExit(f"FATAL: residual {k}={v:.3e} >= 1e-6")
print("ID_RESIDUALS_OK", res)
PY

# 6. Submit next MID evolution job (T_END_NEXT=1100 M for clean sub-1e-3 resolution).
NEXT_JOB_NAME="ecc_mid_t${NEXT_ITER}"
NEXT_SOL_NPZ="${NEXT_TRIAL_DIR}/id_solve/solution.npz"
CPUS_PER_TASK=8
if [[ "${NGPU}" -ge 2 ]]; then CPUS_PER_TASK=4; fi
echo "[$(date)] Submitting ${NEXT_JOB_NAME} (T_END=${T_END_NEXT}, NGPU=${NGPU}, MAX_WALL_S=${NEXT_MAX_WALL_S})..."
sbatch \
  --job-name="${NEXT_JOB_NAME}" \
  --ntasks="${NGPU}" --ntasks-per-node="${NGPU}" --cpus-per-task="${CPUS_PER_TASK}" --gres="gpu:a100:${NGPU}" --time=20:00:00 \
  --output="${NEXT_TRIAL_DIR}/logs/evolve_%x_%j.log" \
  --export="ALL,RUN_DIR=${NEXT_TRIAL_DIR},FIELDS_FILE=${NEXT_TRIAL_DIR}/fields.bin,T_END=${T_END_NEXT},BIN=${BIN},NGPU=${NGPU},MIN_ALPHA_FLOOR=${MIN_ALPHA_FLOOR},MAX_H_OUT=${MAX_H_OUT},MAX_LEGS=${MAX_LEGS},MAX_WALL_S=${NEXT_MAX_WALL_S},MIN_PROGRESS_M=10.0,SCRIPT_PATH=${EVOLVE_SCRIPT},POST_LOOP_SCRIPT=${POST_LOOP_SCRIPT},TP_ROOT=${TP_ROOT},WORK_DIR=${WORK_DIR},TRIAL_ID=${NEXT_TRIAL_ID},ITER_NUM=${NEXT_ITER},MAX_ITER=${MAX_ITER},T_END_NEXT=${T_END_NEXT},OBSERVABLE=${OBSERVABLE},BONDI_TOOL=${BONDI_TOOL},KRYLOV_LIB=${KRYLOV_LIB},COORDS_IN=${COORDS_IN},PREV_SOLUTION_NPZ=${NEXT_SOL_NPZ}" \
  "${EVOLVE_SCRIPT}"
