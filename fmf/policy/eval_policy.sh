#!/usr/bin/env bash
# Evaluate a G1 footstep policy on the test recordings: flat ground, then stepping stones.
# Env: POLICY    policy checkpoint (PPOJax_saved.pkl)                    (required)
#      PRED_DIR  FMF predictions/test from fmf.reconstruction.evaluate    (required)
#      BASE_DIR  optional baseline footsteps in the same format (BASE_NAME, default baseline)
#      LOCO_PY   python of the policy env (default: python on PATH)
#      OUT       output root (default: ../../runs/policy/eval)
#      SIZES     stone sizes in m (default: 0.30 0.25 0.20 0.15); BATCH lowers envs per batch if out of GPU memory
set -euo pipefail
cd "$(dirname "$0")"
: "${POLICY:?set POLICY}" "${PRED_DIR:?set PRED_DIR}"
PY=${LOCO_PY:-python}
OUT=$(realpath -m "${OUT:-../../runs/policy/eval}")
export XLA_PYTHON_CLIENT_PREALLOCATE=false
SRC=(--pred-dir "$PRED_DIR")
[ -n "${BASE_DIR:-}" ] && SRC+=(--baseline-dir "$BASE_DIR" --baseline-name "${BASE_NAME:-baseline}")
mkdir -p "$OUT"

"$PY" evaluate.py --policy "$POLICY" --rollout 30 "${SRC[@]}" --out "$OUT/flat" 2>&1 | tee "$OUT/flat.log"
for d in ${SIZES:-0.30 0.25 0.20 0.15}; do
  "$PY" evaluate.py --policy "$POLICY" --stones "$d" --batch "${BATCH:-2500}" "${SRC[@]}" \
    --out "$OUT/stones_d$d" 2>&1 | tee "$OUT/stones_d$d.log"
done
