# Objects: vision tracking (optional)

Mocap rigid-body object poses are part of the core pipeline (`robomocap.export`). This stage tracks scanned objects
that have no mocap rigid body, with WAPR (render-and-compare 6DoF tracking, SAM2 + DINOv2) on depth from
Fast-FoundationStereo on a head stereo pair (default the eye cameras). Run after sync, rig, canonical and the SMPL-X
fit (hands and wrists from the mocap and `smplx.npz` find the carries).

```bash
python -m robomocap.objects.track <session> --object LittleBox
python -m robomocap.objects.track <session> --pushed PlatformTrolly --on-pushed BigBox:2
```

Meshes come from the release `objects/` folder (`objects/index.json`). Outputs:
`<work>/<session>/objects/<Object>/poses_vision.npz` (and `carries_final.json`, `boxes.npz`, `carry_XX/`).

`robomocap/objects/vision/` holds the tracking tools; they run as scripts with that folder as working directory,
in the WAPR environment (one GPU; developed on H200).

## Setup

```bash
mkdir -p third_party && cd third_party
git clone https://github.com/WangYuLin-SEU/WAPR.git && git -C WAPR checkout f165cec8ebdd48ae6f46d06a46c40d796ab80b71
git clone https://github.com/NVlabs/Fast-FoundationStereo.git
git -C Fast-FoundationStereo checkout 476f4249561f7c79ca707326954f9255643412a6
# Fast-FoundationStereo weights: weights/23-36-37/model_best_bp2_serialize.pth (see its README)
# WAPR: create its environment per its README (python 3.12, torch + CUDA, SAM2, DINOv2, nvdiffrast), then
pip install trimesh av scikit-learn joblib opencv-python-headless scipy
export ROBOMOCAP_THIRD_PARTY=$PWD          # default <repo>/third_party (FoundationStereo / Fast-FoundationStereo)
export WAPR_CACHE_DIR=... HF_HOME=... TORCH_HOME=...   # model caches
export WAPR_RENDERER=nvdiffrast STEREO_BACKEND=ffs     # as used for the release
```

`ROBOMOCAP_DATA` is passed to the tools by `robomocap.objects.track` (calibration and videos are read from the
input release). `vision/models/hold_classifier*.joblib` is the carried/not-carried classifier on hand features.
