# Scene reconstruction (optional)

Static scene of a session with MapAnything (facebook/map-anything V1.1), placed with our own camera poses
(`cameras_zup.npz`), so it lands in the same canonical Z-up frame as `smplx.npz`. The body (and tracked objects)
are removed per view before TSDF fusion. Run after sync, rig, canonical and the SMPL-X fit.

```bash
python -m robomocap.scene.reconstruct <session>                        # infer, fuse, qc
python -m robomocap.scene.reconstruct <session> --tracked-objects      # also clear objects/<Object>/poses_vision.npz
python -m robomocap.scene.reconstruct <session> --stages fuse --voxel-m 0.015
```

Outputs in `<work>/<session>/scene/`: `views.npz`, `infer.json` (released as `scene/`), `scene_mesh.ply`,
`occupancy.npz`, `scene_points.ply`, `scene.json`.

## Environment (GPU, 24 GB+)

Python 3.12, CUDA 12.8:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install "git+https://github.com/facebookresearch/map-anything.git" --no-deps   # mapanything 1.1.4
pip install uniception==0.1.7 open3d==0.19.0 smplx==0.1.28 scikit-image trimesh opencv-python-headless scipy \
    huggingface-hub hydra-core omegaconf einops timm
pip install -e /path/to/RoboMoCap --no-deps
```

The model weights download from the Hugging Face hub on first use; set `HF_HOME` / `TORCH_HOME` to a disk with
space. SMPL-X model files are read from `$ROBOMOCAP_MODELS/smplx/`. About 70 s per session on an H200.
