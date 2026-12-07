<div align="center">

# RoboMoCap

**A Large-Scale Whole-Body Motion Capture Dataset with Egocentric Vision for Robot Learning**

Mayur Deshmukh<sup>1</sup>,
Junyi Li<sup>2</sup>,
Aaron Tung<sup>2</sup>,
Nikash Bhardwaj<sup>3</sup>, <br>
Ademi Adeniji<sup>3</sup>,
Vincent Liu<sup>3</sup>,
Michael Cho<sup>2</sup>,
Jiafei Duan<sup>1</sup>
<br> <br>
<sup>1</sup>MAGIC Lab, National University of Singapore &nbsp;
<sup>2</sup>BitRobot &nbsp;
<sup>3</sup>Grounded Superintelligence
<br>

[Paper](https://bitrobot-foundation.github.io/robomocap/RoboMoCap.pdf) ·
[arXiv](https://arxiv.org/abs/2611.10994) ·
[Project Page](https://bitrobot-foundation.github.io/robomocap/) ·
[Dataset](https://huggingface.co/datasets/BitRobot/robocap-body) ·
[BibTeX](#citation)

<a href="assets/teaser.mp4"><img src="assets/teaser.gif" alt="RoboMoCap teaser" width="100%"></a>

</div>

## Overview

<p align="center">
  <img src="assets/overview.png" alt="RoboMoCap overview" width="100%">
</p>

RoboMoCap pairs multimodal first-person observations with optical whole-body motion capture for humanoid robot
learning. With six head-mounted and two wrist-mounted cameras, the dataset captures diverse locomotion and
loco-manipulation behaviours, from everyday walking to dynamic movements and complex object interactions. Optical
motion capture gives accurate supervision for lower-body movement, foot placement and whole-body coordination,
beyond what the egocentric cameras can see.

- **200+ hours** of recording
- **14** participants
- **5TB+** of data
- **290+** captured actions

| Modality | Description |
| --- | --- |
| **Egocentric sensing ([RoboCap](https://robocap.io/))** | Six head-mounted cameras provide forward, downward, and side views, alongside IMU, magnetometer measurements, and WAV audio. |
| **Wrist sensing ([RoboWrist](https://robocap.io/))** | Left and right wrist cameras record close-range hand-object interactions, alongside IMU and magnetometer measurements. |
| **Whole-body motion** | A 53-marker [NOKOV](https://en.nokov.com/) optical mocap setup records whole-body motion at 120 Hz, including leg and foot movement outside the wearable camera views. |
| **External video** | [NOKOV](https://en.nokov.com/)'s third-person video records the participant, manipulated objects, and the surrounding space. |
| **Object motion** | Reflective markers track manipulated objects alongside the participant's body motion. |
| **Object geometry** | Textured 3D scans preserve the shape and appearance of objects used in the recordings. |
| **Hand pose** | Hand pose complements wrist video to describe hand movements during interaction. |

This repository contains the dataset processing code (HF release raw/ -> released motions, cameras and sensors),
and the code for FMF: footstep reconstruction from egocentric head cameras, and a Unitree G1 policy that walks the
reconstructed footsteps.

## Contents

- [Repository Layout](#repository-layout)
- [Setup](#setup)
- [Checkpoints](#checkpoints)
- [Reconstruction](#reconstruction)
- [Policy](#policy)
- [Dataset Processing](#dataset-processing)
- [Reproducing the Paper](#reproducing-the-paper)
- [License](#license)
- [Citation](#citation)

## Repository Layout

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
splits/          splits.json: train / val / test session keys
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

Released as assets of the [v1.0 GitHub release](https://github.com/MAGICLAB-NUS/RoboMoCap/releases/tag/v1.0).

| File | Size | Description |
|---|---|---|
| `fmf_eye_step28854.pt` | 32 MB | FMF, eye cameras, step 28854 (paper model) |
| `g1_policy_stage1i.pkl` | 5.7 MB | G1 footstep policy (paper policy) |
| `fmf_step25648_test_footsteps.tar.gz` | 1.7 MB | FMF footsteps on the test recordings used in the robot table (see below) |

```bash
URL=https://github.com/MAGICLAB-NUS/RoboMoCap/releases/download/v1.0
mkdir -p checkpoints data
wget -P checkpoints $URL/fmf_eye_step28854.pt $URL/g1_policy_stage1i.pkl
wget -qO- $URL/fmf_step25648_test_footsteps.tar.gz | tar xz -C data
wget -qO- $URL/SHA256SUMS   # checksums of the three files
```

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

## Dataset Processing

`robomocap` rebuilds the released motions, cameras and sensors of a session from the HF release (`raw/`, `videos/`,
`calibration/`, `metadata/`): clock sync, rig calibration, canonical frame, SMPL-X fit, marker relabelling, and the
optional hands, objects and scene stages.

```bash
conda env create -f environment.processing.yml && conda activate robomocap
export ROBOMOCAP_DATA=/path/to/robomocap ROBOMOCAP_MODELS=/path/to/body_models
python -m robomocap.scripts.preprocess_session actions/locomotion_primitives/P01/session_013
```

See [robomocap/README.md](robomocap/README.md) for the stages, data tables and the differences from the pipeline
that produced the release.

## Reproducing the Paper

| Result | Command |
|---|---|
| Footstep reconstruction tables | `python -m fmf.reconstruction.evaluate --ckpt checkpoints/fmf_eye_step28854.pt` |
| Robot table | `PRED_DIR=../../data/fmf_step25648_test_footsteps POLICY=../../checkpoints/g1_policy_stage1i.pkl ./eval_policy.sh` (in `fmf/policy`) |

The robot experiments were run on footstep predictions from an intermediate checkpoint (step 25648) of the same
training run, whose weights were not kept; `fmf_step25648_test_footsteps` contains exactly those predictions. The
physics simulation is not bit-reproducible on the GPU, so robot metrics vary by a few tenths of a point between runs.

## License

Code and checkpoints are released under the [MIT License](LICENSE). The dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Third-party models keep their own licenses and are not redistributed here: the DINOv3 backbone (downloaded by
`fmf.reconstruction.models.setup_backbone`, [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)),
the SMPL-X body model used by `robomocap/fit` ([SMPL-X license](https://smpl-x.is.tue.mpg.de/modellicense.html)), and the
Mamba-2 kernels (downloaded by `fmf.reconstruction.models.setup_mamba`, Apache-2.0).

## Citation

```bibtex
@misc{deshmukh2026robomocap,
  title         = {{RoboMoCap}: A Large-Scale Whole-Body Motion Capture Dataset with Egocentric Vision for Robot Learning},
  author        = {Deshmukh, Mayur and Tung, Aaron and Li, Junyi and Bhardwaj, Nikash and Adeniji, Ademi and Liu, Vincent and Cho, Michael and Duan, Jiafei},
  year          = {2026},
  eprint        = {2611.10994},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2611.10994},
  url           = {https://arxiv.org/abs/2611.10994}
}
```
