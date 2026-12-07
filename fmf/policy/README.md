# G1 footstep policy

A Unitree G1 (29 DoF) policy that places its feet on a commanded sequence of footholds, trained with PPO in MuJoCo MJX
on loco-mujoco. At test time the footholds come from FMF reconstructions.

| File | Role |
|---|---|
| `common.py` | constants (G1 leg 0.641 m, stance width 0.237 m), human to G1 program conversion (Froude scaling, clipping) |
| `bank.py` | program bank: GT (train participants, all families except SM) + FMF-error variants + synthetic |
| `error_model.py` | FMF error model fitted on validation participants only (timing, footprint, miss / false / swap) |
| `synthetic.py` | synthetic footstep sessions for rare commands |
| `goal.py` | `FootstepProgramGoal`: replays programs; 40-D command (1 s contact schedule + next 2 footholds per foot) |
| `reward.py` | `FootstepProgramReward`: foothold tracking, contact-schedule match, clearance, regularization |
| `randomizer.py` | joint armature randomized relative to the model value |
| `stones.py` | stepping-stone terrain (evaluation) |
| `train.py` | MJX PPO training (registers goal, reward, randomizer, terrain) |
| `evaluate.py`, `eval_metrics.py` | evaluation on test participants; timing-free foothold recall |
| `check_env.py` | CPU functional check |
| `lineage/` | Hydra configs of the five training stages of the released policy |
| `data/` | program bank (`bank_v1.npz`, 7663 sessions) and FMF error model (`error_model_v1.npz`) |
| `conf_g1_eval.yaml` | evaluation config (randomization switched off in `evaluate.py`) |

## Setup

```bash
conda env create -f environment.policy.yml && conda activate fmf-policy   # from the repo root
cd fmf/policy
python check_env.py 4 50
```

Training needs only this directory and loco-mujoco (pinned fork `MontenegroAlessandro/loco-mujoco@6f7749b`);
the bank is committed, so no dataset is required.

## Train

```bash
LOCO_PY=$(which python) ./train_policy.sh      # OUT=<dir> (default runs/policy), NUM_ENVS=4096 (~21 GB)
```

The released policy was trained in five stages, each resuming from the previous stage's best checkpoint:
`stage1b` (400M steps, from scratch) -> `stage1f` (25M) -> `stage1g` (400M, arms held at nominal) -> `stage1h` (300M,
upper-body smoothing) -> `stage1i` (300M, relative armature randomization, waist velocity penalty). `train_policy.sh`
replays this lineage from `lineage/*.yaml`; re-running resumes from the last finished stage. `NOFMF=1` trains the
ablation without FMF-error programs (bank weights GT / FMF-error / synthetic 0.8 / 0 / 0.2 instead of 0.5 / 0.3 / 0.2).
MJX training is not bit-reproducible across runs.

## Evaluate

Needs the dataset cache (`FMF_DATA`, `FMF_CACHE`, as in the top-level README) and FMF test predictions from
`fmf.reconstruction.evaluate`.

```bash
POLICY=../../checkpoints/g1_policy_stage1i.pkl PRED_DIR=../../runs/eval_fmf/predictions/test \
  LOCO_PY=$(which python) ./eval_policy.sh
```

This runs 20 s windows from the test recordings on flat ground (30 s rollouts) and on square stepping
stones of 30 / 25 / 20 / 15 cm placed at the GT footholds. Each window is driven by GT footsteps and by FMF
footsteps from the same anchor; add `BASE_DIR=<dir> BASE_NAME=<name>` for another method's footsteps in the FMF
prediction format. Metrics: falls, timing-free GT-foothold recall at 5 / 10 / 15 cm, landing error.
Results vary slightly between runs (GPU physics). The paper's robot table uses the FMF footsteps in
`fmf_step25648_test_footsteps` (see the top-level README).

Rebuilding the bank (optional): `python error_model.py --pred-dir <FMF val predictions>` then `python bank.py`
(outputs to `$FMF_G1_OUT`, default `runs/policy`). The released bank was built from an earlier FMF checkpoint's
validation predictions.
