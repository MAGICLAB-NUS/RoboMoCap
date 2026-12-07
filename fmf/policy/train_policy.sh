#!/usr/bin/env bash
# Train the final G1 footstep policy (stage 1i) from scratch by replaying its lineage:
#   1b 400M -> 1f 25M -> 1g 400M -> 1h 300M -> 1i 300M  (each from lineage/<stage>.yaml, the run's saved Hydra config)
# Each stage resumes from the previous stage's best checkpoint (chunks.json). Finished stages are skipped on re-run.
#
# Env: LOCO_PY  python of the loco-mujoco env      (default: python on PATH)
#      OUT      output root for runs               (default: ../../runs/policy)
#      BANK     program bank                       (default: data/bank_v1.npz)
#      NUM_ENVS parallel envs (4096 needs ~21 GB)   (default: 4096)
#      NOFMF=1  FMF-bias ablation (bank weights GT/FMF-error/synthetic 0.8/0/0.2)
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
PY=${LOCO_PY:-python}
OUT=$(realpath -m "${OUT:-$HERE/../../runs/policy}")
BANK=$(realpath "${BANK:-$HERE/data/bank_v1.npz}")
NUM_ENVS=${NUM_ENVS:-4096}
EXTRA=()
[ "${NOFMF:-0}" = 1 ] && EXTRA+=("experiment.env_params.goal_params.kind_weights=[0.8,0.0,0.2]")
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
export WANDB_MODE=${WANDB_MODE:-offline} RECORD_POLICY=false
mkdir -p "$OUT"

best_of() { "$PY" -c "import json;print(json.load(open('$1/chunks.json'))['best']['path'])"; }

stage() {   # stage steps resume_path_or_none
  local run=$OUT/$1 res=("experiment.resume_from_path=null")
  if [ -f "$run/DONE" ]; then echo "skip $1 (done)"; return; fi
  mkdir -p "$run"
  [ "$3" != none ] && res=("experiment.resume_from_path=$3")
  echo "$(date) $1 from $3" | tee -a "$OUT/lineage.log"
  "$PY" train.py --config-path "$HERE/lineage" --config-name "$1" \
    experiment.num_envs="$NUM_ENVS" experiment.total_timesteps="$2" \
    experiment.env_params.goal_params.bank_path="$BANK" \
    "${res[@]}" ${EXTRA[@]+"${EXTRA[@]}"} hydra.run.dir="$run" 2>&1 | tee "$run/train.log"
  touch "$run/DONE"
  echo "$(date) $1 best $(best_of "$run")" | tee -a "$OUT/lineage.log"
}

stage stage1b 4e8 none
stage stage1f 2.5e7 "$(best_of "$OUT/stage1b")"
stage stage1g 4e8 "$(best_of "$OUT/stage1f")"
stage stage1h 3e8 "$(best_of "$OUT/stage1g")"
stage stage1i 3e8 "$(best_of "$OUT/stage1h")"
echo "final policy: $(best_of "$OUT/stage1i")" | tee -a "$OUT/lineage.log"
