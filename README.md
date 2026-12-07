# RoboMoCap

RoboMoCap: A Large-Scale Whole-Body Motion Capture Dataset with Egocentric Vision for Robot Learning

This repository contains the dataset processing code (raw capture -> released motions, cameras and sensors), and the
code for FMF: footstep reconstruction from egocentric head cameras, and a Unitree G1 policy that walks the
reconstructed footsteps.

| Component | Path | Environment |
|---|---|---|
| Footstep reconstruction (PyTorch) | `fmf/reconstruction`, configs in `fmf/configs/reconstruction` | `environment.reconstruction.yml` |
| G1 footstep policy (JAX / MuJoCo MJX) | `fmf/policy` | `environment.policy.yml` |
| Dataset processing | `robomocap` (see [robomocap/README.md](robomocap/README.md)) | `environment.processing.yml` |

```
robomocap/       dataset processing: HF release raw/ -> released motions, cameras, sensors
fmf/
  reconstruction/
    data/        session I/O, cameras, contact labels, cache preparation, splits, dense training targets
    video/       NVDEC decoding with PTS-aware CPU fallback, input frames, video audit
    models/      DINOv3 backbone wrapper, Mamba-2, anchor model, FMF model, setup scripts
    inference/   recording-level inference and decoding
    losses/      contact, anchor and dense foot-motion losses
    training/    batching, graceful stop, throughput timing
    train.py     training entry point
    evaluate.py  evaluation entry point
  configs/reconstruction/   core.yaml <- anchors.yaml <- fmf.yaml <- fmf_rtx5090.yaml (paper setting)
  policy/        G1 footstep policy (see fmf/policy/README.md)
splits/          splits.json: train / val / test session keys (3563 / 445 / 543)
tests/
```

## Setup

```bash
conda env create -f environment.reconstruction.yml && conda activate fmf
python -m fmf.reconstruction.models.setup_mamba      # pinned Mamba-2 Triton kernels (state-spaces/mamba@e9594ce)
python -m fmf.reconstruction.models.preflight        # checks the kernels against the reference on your GPU
python -m fmf.reconstruction.models.setup_backbone   # DINOv3 ViT-B/16 -> checkpoints/dinov3_vitb16
```

Paths are set with environment variables (defaults are relative to the repository root):

| Variable | Default | Content |
|---|---|---|
| `FMF_DATA` | `data/dataset` | dataset release root |
| `FMF_CACHE` | `data/cache` | prepared observations, labels and training targets |
| `FMF_CHECKPOINTS` | `checkpoints` | backbone and model checkpoints |
| `FMF_RUNS` | `runs` | training runs |

## Checkpoints

| File | Description |
|---|---|
| `fmf_eye_step28854.pt` | FMF, eye cameras, step 28854 (paper model) |
| `g1_policy_stage1i.pkl` | G1 footstep policy (paper policy) |
| `fmf_step25648_test_footsteps.tar.gz` | FMF footsteps on the test recordings used in the robot table (see below) |

Download links: TODO. Place the checkpoints in `checkpoints/` and extract the footsteps into `data/`.

## Reconstruction

```bash
python -m fmf.reconstruction.data.prepare --workers 12     # observations + labels cache

# Evaluate the released model (445 val / 543 test recordings; decoding thresholds tuned on val)
python -m fmf.reconstruction.evaluate --ckpt checkpoints/fmf_eye_step28854.pt --out runs/eval_fmf

# Train from scratch (one RTX 5090; re-run the same command to resume)
python -m fmf.reconstruction.data.targets --config fmf/configs/reconstruction/fmf_rtx5090.yaml
python -m fmf.reconstruction.train --config fmf/configs/reconstruction/fmf_rtx5090.yaml
```

Training selects the best checkpoint on the val recordings and evaluates it on test. The released checkpoint was
selected on the locomotion-primitive subset of val (135 recordings), so a retrained model can be picked at a slightly
different step.

Predictions are written per recording to `<out>/predictions/{val,test}/<key>.npz` (`pred`: one row per footstep,
`side, start, end, cens_start, cens_end, x, y, yaw, n_stable, gate`; `probability`: dense contact probabilities).

**Reproducibility.** The Mamba-2 Triton kernels are autotuned by timing on first use. Different kernel choices
change contact probabilities by up to about 0.01 and can move a footstep boundary by one or two frames (10-20 ms);
the original and released code show the same variation.

## Policy

See [fmf/policy/README.md](fmf/policy/README.md).

## Reproducing the paper

| Result | Command |
|---|---|
| Footstep reconstruction tables | `python -m fmf.reconstruction.evaluate --ckpt checkpoints/fmf_eye_step28854.pt` |
| Robot table | `PRED_DIR=../../data/fmf_step25648_test_footsteps POLICY=../../checkpoints/g1_policy_stage1i.pkl ./eval_policy.sh` (in `fmf/policy`) |

The robot experiments were run on footstep predictions from an intermediate checkpoint (step 25648) of the same
training run, whose weights were not kept; `fmf_step25648_test_footsteps` contains exactly those predictions. The
physics simulation is not bit-reproducible on the GPU, so robot metrics vary by a few tenths of a point between runs.

## License

TODO

## Citation

TODO
