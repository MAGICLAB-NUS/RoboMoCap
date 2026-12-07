"""Kalibr equidistant (Kannala-Brandt) fisheye cameras: calibration loading, projection and pixel rays."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from fmf.reconstruction.common import DATA

CALIB_ROOT = DATA / "calibration"
PAIRS = {"eye": ("left_eye", "right_eye"), "front": ("left_front", "right_front")}


@lru_cache(None)
def load_calib(device):
    d = json.loads((CALIB_ROOT / device / "camera_calibration_server.json").read_text())
    out = {}
    for name, c in d["cameras"].items():
        i = c["intrinsics"]
        out[name] = dict(K=np.array([i["fx"], i["fy"], i["cx"], i["cy"]]), D=np.array(c["distortion_coeffs"], float),
                         size=(i["width"], i["height"]), T_cam_imu=np.array(c["extrinsics"]["T_cam_imu"], float),
                         dt=float(c["extrinsics"].get("timeshift_cam_imu", 0.0)))
    return out


def project(p_cam, K, D, max_theta=np.deg2rad(95)):
    """p_cam: (..., 3) camera-frame points -> (..., 2) pixels and validity (in front of the fisheye limit)."""
    x, y, z = p_cam[..., 0], p_cam[..., 1], p_cam[..., 2]
    r = np.sqrt(x * x + y * y)
    th = np.arctan2(r, z)
    t2 = th * th
    thd = th * (1 + D[0] * t2 + D[1] * t2 ** 2 + D[2] * t2 ** 3 + D[3] * t2 ** 4)
    s = np.where(r > 1e-9, thd / np.maximum(r, 1e-9), 1.0)
    uv = np.stack([K[0] * s * x + K[2], K[1] * s * y + K[3]], -1)
    return uv, th < max_theta


def unproject(uv, K, D, iters=10):
    """Pixels -> unit rays in the camera frame (Newton on theta_d)."""
    mx, my = (uv[..., 0] - K[2]) / K[0], (uv[..., 1] - K[3]) / K[1]
    thd = np.sqrt(mx * mx + my * my)
    th = thd.copy()
    for _ in range(iters):
        t2 = th * th
        f = th * (1 + D[0] * t2 + D[1] * t2 ** 2 + D[2] * t2 ** 3 + D[3] * t2 ** 4) - thd
        df = 1 + 3 * D[0] * t2 + 5 * D[1] * t2 ** 2 + 7 * D[2] * t2 ** 3 + 9 * D[3] * t2 ** 4
        th = th - f / df
    s = np.where(thd > 1e-9, np.sin(th) / np.maximum(thd, 1e-9), 1.0)
    return np.stack([mx * s, my * s, np.cos(th)], -1)


def patch_rays(cam, grid_hw):
    """Unit rays (H, W, 3) at the centres of a patch grid covering the full native image."""
    w, h = cam["size"]
    gh, gw = grid_hw
    u = (np.arange(gw) + 0.5) * w / gw
    v = (np.arange(gh) + 0.5) * h / gh
    uv = np.stack(np.meshgrid(u, v), -1)
    return unproject(uv, cam["K"], cam["D"]).astype(np.float32)
