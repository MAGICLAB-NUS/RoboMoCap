"""Stereo disparity on rectified pairs, returned as metric depth in the rectified left camera.

Backends (one per process: both repos ship a top-level `core` package):
    ffs  Fast-FoundationStereo (CVPR 2026, default); ~10x faster than fs
    fs   FoundationStereo (ViT-L, 32 refinement iterations)
"""
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

# clones of FoundationStereo / Fast-FoundationStereo with their weights (see robomocap/objects/README.md)
TP = Path(os.environ.get("ROBOMOCAP_THIRD_PARTY", Path(__file__).resolve().parents[3] / "third_party"))
CKPT = {"fs": TP / "FoundationStereo/pretrained_models/pretrained_models/23-51-11/model_best_bp2.pth",
        "ffs": TP / "Fast-FoundationStereo/weights/23-36-37/model_best_bp2_serialize.pth"}
REPO = {"fs": TP / "FoundationStereo", "ffs": TP / "Fast-FoundationStereo"}
ITERS = {"fs": 32, "ffs": 8}
DEFAULT_BACKEND = os.environ.get("STEREO_BACKEND", "ffs")


class StereoDepth:
    def __init__(self, backend=DEFAULT_BACKEND, ckpt=None, valid_iters=None, max_disp=416, device="cuda"):
        if backend not in CKPT:
            raise ValueError(f"stereo backend {backend!r}: choose from {sorted(CKPT)}")
        loaded = sys.modules.get("core")
        if loaded is not None and Path(loaded.__path__[0]).parent != REPO[backend]:
            raise RuntimeError("another stereo backend's `core` package is already imported; one backend per process")
        self.backend, self.device = backend, device
        self.disp_offset = 0.0  # px, per-session correction from stereo_offset.py
        self.iters = valid_iters or ITERS[backend]
        ckpt = Path(ckpt or CKPT[backend])
        if backend == "fs":
            sys.path.insert(0, str(REPO[backend]))
            try:
                import open3d  # noqa: F401
            except ImportError:  # only used by FoundationStereo's point-cloud utils
                sys.modules["open3d"] = types.ModuleType("open3d")
            from omegaconf import OmegaConf
            from core.foundation_stereo import FoundationStereo
            cfg = OmegaConf.load(ckpt.parent / "cfg.yaml")
            cfg.setdefault("vit_size", "vitl")
            cfg.valid_iters = self.iters
            self.model = FoundationStereo(cfg)
            self.model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
            self.kw = {}
        else:
            sys.path.insert(0, str(REPO[backend]))
            self.model = torch.load(ckpt, map_location="cpu", weights_only=False)  # serialized nn.Module
            self.model.args.valid_iters, self.model.args.max_disp = self.iters, max_disp
            self.kw = {"optimize_build_volume": "pytorch1"}
        from core.utils.utils import InputPadder
        self.InputPadder = InputPadder
        self.model.to(device).eval()

    @torch.no_grad()
    def disparity(self, left_rgb, right_rgb):
        H, W = left_rgb.shape[:2]
        a = torch.as_tensor(left_rgb, device=self.device).float()[None].permute(0, 3, 1, 2)
        b = torch.as_tensor(right_rgb, device=self.device).float()[None].permute(0, 3, 1, 2)
        pad = self.InputPadder(a.shape, divis_by=32, force_square=False)
        a, b = pad.pad(a, b)
        with torch.autocast("cuda", dtype=torch.float16):
            d = self.model.forward(a, b, iters=self.iters, test_mode=True, **self.kw)
        return pad.unpad(d.float()).cpu().numpy().reshape(H, W).clip(0, None)

    def depth(self, rig, left_rgb, right_rgb, max_depth_m=4.0):
        disp = self.disparity(left_rgb, right_rgb)
        if self.disp_offset:
            disp = np.where(disp > 0, disp + self.disp_offset, 0)
        z = rig.depth_from_disparity(disp)
        # Drop pixels whose match falls outside the right image (no valid correspondence).
        xs = np.arange(disp.shape[1])[None, :]
        z[(xs - disp) < 0] = 0
        z[(z <= 0) | (z > max_depth_m)] = 0
        return z, disp
